"""Order manager: submit, track and clean up orders.

  * Idempotent: client_id = f"{asof}-{symbol}-{side}"; re-running a cycle can't double-submit.
  * Every entry goes through the RiskEngine immediately before submission.
  * Every open position must carry a protective stop; `reconcile_stops` enforces it.
  * Exits cancel the resting stop first (else you can end up short).
"""
from __future__ import annotations

import pandas as pd

from arsmr.db import Database
from arsmr.execution.broker import Broker, Order
from arsmr.risk.engine import OrderIntent, PortfolioState, RiskEngine


class OrderManager:
    def __init__(self, broker: Broker, risk: RiskEngine, db: Database):
        self.broker, self.risk, self.db = broker, risk, db

    def portfolio_state(self) -> PortfolioState:
        acct, pos = self.broker.get_account(), self.broker.get_positions()
        peak = self.db.peak_equity()
        return PortfolioState(
            equity=acct.equity, cash=acct.cash,
            positions={s: p.market_value for s, p in pos.items()},
            day_start_equity=self.db.day_start_equity(),
            peak_equity=max(peak, acct.equity) if peak else acct.equity,
            new_orders_today=self.db.orders_today())

    def submit_entry(self, intent: OrderIntent, data_ok: bool, allow_new_longs: bool) -> Order | None:
        cid = f"{intent.asof}-{intent.symbol}-buy"
        if self.db.order_exists(cid):
            return None
        state = self.portfolio_state()
        dec = self.risk.check(intent, state, data_ok, allow_new_longs)
        if not dec.approved:
            self.db.log("INFO", "risk", f"BLOCKED {intent.symbol}: {dec.reasons}")
            self.db.record_order(client_id=cid, symbol=intent.symbol, side="buy", qty=intent.qty,
                                 order_type="market", status="blocked", reason=";".join(dec.reasons))
            return None
        if dec.reasons:
            self.db.log("INFO", "risk", f"RESIZED {intent.symbol}: {dec.reasons}")
        o = self.broker.submit(Order(intent.symbol, "buy", dec.qty, client_id=cid))
        self.db.record_order(client_id=cid, symbol=o.symbol, side="buy", qty=o.qty, order_type="market",
                             status=o.status, broker_id=o.id, fill_price=o.fill_price, reason=intent.reason)
        if o.status == "filled":
            self.db.upsert_position(o.symbol, intent.strategy, intent.asof, o.fill_price,
                                    intent.stop_price, o.filled_qty)
        return o

    def submit_exit(self, symbol: str, reason: str, asof: str) -> Order | None:
        cid = f"{asof}-{symbol}-sell"
        if self.db.order_exists(cid):
            return None
        pos = self.broker.get_positions().get(symbol)
        if not pos:
            self.db.delete_position(symbol)
            return None
        for o in self.broker.open_orders():                 # cancel protective stop first
            if o.symbol == symbol:
                self.broker.cancel(o.id)
        o = self.broker.submit(Order(symbol, "sell", pos.qty, client_id=cid))
        self.db.record_order(client_id=cid, symbol=symbol, side="sell", qty=pos.qty, order_type="market",
                             status=o.status, broker_id=o.id, fill_price=o.fill_price, reason=reason)
        if o.status == "filled":
            self.db.delete_position(symbol)
        return o

    def sync_closed_positions(self) -> list[str]:
        """Positions we track but the broker no longer holds were closed broker-side (stop hit)."""
        held = set(self.broker.get_positions())
        gone = [s for s in self.db.get_positions_meta() if s not in held]
        for s in gone:
            self.db.delete_position(s)
            self.db.log("INFO", "exec", f"{s} no longer held at broker (protective stop or external close)")
        return gone

    def reconcile_stops(self) -> list[str]:
        """Guarantee a resting stop for every position. Returns symbols that were fixed."""
        fixed = []
        meta = self.db.get_positions_meta()
        stops = {o.symbol for o in self.broker.open_orders() if o.order_type == "stop"}
        for sym, pos in self.broker.get_positions().items():
            if sym in stops:
                continue
            m = meta.get(sym)
            if not m:
                self.db.log("ERROR", "reconcile", f"{sym} held at broker but unknown to DB (orphan!)")
                continue
            o = self.broker.submit(Order(sym, "sell", pos.qty, "stop", m["stop_price"],
                                         client_id=f"stop-{sym}-{pd.Timestamp.now().strftime('%Y%m%d%H%M%S')}"))
            if o.status == "rejected":
                self.db.log("ERROR", "reconcile", f"stop for {sym} REJECTED")
            else:
                fixed.append(sym)
        return fixed
