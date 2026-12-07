"""Orchestration. Two phases, mirroring how the labels were built:

  decision cycle  (after the close, day t)   : data -> validate -> features -> regime -> ML -> signals
                                               -> optimizer -> store pending intents
  execution cycle (next morning, day t+1)    : risk-check + submit pending intents, exits, stops

Separating "decide" from "execute" gives a natural audit point and means a
crash between phases can never produce a half-formed order.
"""
from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from arsmr.config import Settings
from arsmr.data.market_data import MarketDataProvider, Panels
from arsmr.data.validation import validate_bars
from arsmr.db import Database
from arsmr.execution.broker import Broker
from arsmr.execution.order_manager import OrderManager
from arsmr.features.engineering import build_features, market_context
from arsmr.ml.engine import MLEngine
from arsmr.monitoring.monitor import Monitor
from arsmr.portfolio.optimizer import optimize
from arsmr.regime.rules import RegimeDetector, RuleBasedRegimeDetector
from arsmr.risk.engine import OrderIntent, RiskEngine
from arsmr.strategy.signals import SignalGenerator


class TradingPipeline:
    def __init__(self, settings: Settings, provider: MarketDataProvider, broker: Broker, db: Database,
                 model: MLEngine, symbols: list[str], regime_detector: RegimeDetector | None = None):
        self.s, self.provider, self.broker, self.db = settings, provider, broker, db
        self.model, self.symbols = model, symbols
        self.regime_detector = regime_detector or RuleBasedRegimeDetector(settings.regime)
        self.risk = RiskEngine(settings.risk)
        self.om = OrderManager(broker, self.risk, db)
        self.monitor = Monitor(broker, db)
        self.signals = SignalGenerator(settings)
        self._data_ok, self._allow_longs = False, False

    # ------------------------------------------------------------------ decide
    def run_decision_cycle(self, today: date | None = None) -> list[OrderIntent]:
        today = today or date.today()
        bm = self.s.universe.benchmark
        bars = self.provider.get_daily_bars(self.symbols + [bm], today - timedelta(days=self.s.lookback_calendar_days), today)
        if bars.empty:
            self.db.log("ERROR", "data", "provider returned no bars; no decisions made")
            self._data_ok = False
            return []
        asof = bars["date"].max()
        report = validate_bars(bars, asof, bm, self.s.validation)
        self.db.log("INFO", "data", report.summary())
        self._data_ok = not report.fatal
        if report.fatal:
            self.db.log("ERROR", "data", "FATAL data problem: no new entries this cycle")
            return []
        bars = bars[~bars["symbol"].isin(report.excluded)]

        panels = Panels.from_bars(bars)
        feats = build_features(panels, bm, self.s.momentum)
        f_asof = feats.xs(asof, level="date")
        bench, breadth = market_context(panels, bm)
        regime = self.regime_detector.current(bench, breadth)
        self._allow_longs = regime.allow_new_longs
        self.db.log("INFO", "regime", f"{regime.regime.value} {regime.metrics}")

        ml = self.model.predict(feats[feats.index.get_level_values("date") == asof])
        ml_asof = ml.xs(asof, level="date")

        # exits first: free slots/cash before deciding entries
        meta = self.db.get_positions_meta()
        for ex in self.signals.exits(meta, f_asof, regime):
            self.db.save_intent(str(asof.date()), ex.symbol, "sell", {"reason": ex.reason})
            self.db.log("INFO", "signal", f"EXIT {ex.symbol}: {ex.reason}")
        exiting = {s for (_, s, side, _) in self.db.load_pending() if side == "sell"}

        state = self.om.portfolio_state()
        held = set(state.positions)
        slots = self.s.risk.max_positions - len(held - exiting)
        sigs = self.signals.entries(f_asof, ml_asof, regime, slots, held)
        for sg in sigs:
            self.db.execute("INSERT OR REPLACE INTO signals VALUES (?,?,?,?,?,?,?,?,?)",
                            (sg.asof, sg.symbol, sg.strategy, sg.score, sg.p_outperform, sg.exp_excess,
                             sg.ref_price, sg.stop_price, sg.regime))
        rets = panels.close.pct_change().tail(60).drop(columns=[bm], errors="ignore")
        intents = optimize(sigs, state, regime, rets, self.s.risk)
        for it in intents:
            self.db.save_intent(it.asof, it.symbol, "buy", {
                "qty": it.qty, "ref_price": it.ref_price, "stop_price": it.stop_price,
                "strategy": it.strategy, "dollar_vol_20": it.dollar_vol_20, "reason": it.reason})
        self.db.log("INFO", "decision", f"{len(intents)} entries, {len(exiting)} exits queued for {asof.date()}")
        return intents

    # ----------------------------------------------------------------- execute
    def run_execution_cycle(self) -> dict:
        if not self.broker.is_market_open():
            self.db.log("INFO", "exec", "market closed; skipping execution")
            return {"skipped": True}
        pending = self.db.load_pending()
        sells = [p for p in pending if p[2] == "sell"]
        buys = [p for p in pending if p[2] == "buy"]
        done = {"exits": 0, "entries": 0, "blocked": 0}
        self.om.sync_closed_positions()                        # positions closed by broker-side stops

        for asof, sym, _, payload in sells:                    # risk reduction first
            o = self.om.submit_exit(sym, payload["reason"], asof)
            self.db.mark_intent(asof, sym, "sell", "done")
            done["exits"] += int(bool(o and o.status == "filled"))

        for asof, sym, _, p in buys:
            intent = OrderIntent(sym, "buy", p["qty"], p["ref_price"], p["stop_price"], p["strategy"],
                                 p["dollar_vol_20"], p["reason"], asof)
            o = self.om.submit_entry(intent, self._data_ok_for_exec(), True)
            self.db.mark_intent(asof, sym, "buy", "done")
            if o and o.status == "filled":
                done["entries"] += 1
            else:
                done["blocked"] += 1

        self.om.reconcile_stops()
        self.monitor.snapshot()
        self.monitor.health_check()
        return done

    def health_check(self) -> list[str]:
        """Sync broker-side closes first so a stop that just fired isn't reported as a mismatch."""
        self.om.sync_closed_positions()
        return self.monitor.health_check()

    def _data_ok_for_exec(self) -> bool:
        # Execution runs in a separate process in production: derive from the latest persisted log instead.
        r = self.db.query("SELECT message FROM events WHERE component='data' ORDER BY rowid DESC LIMIT 1")
        return not (r and r[0]["message"].startswith("FATAL"))
