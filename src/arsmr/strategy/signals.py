"""Signal generator: candidates + ML scores + regime  ->  entry signals with stops.
Also evaluates exit rules for open positions."""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd

from arsmr.config import Settings
from arsmr.regime.rules import Regime, RegimeState
from arsmr.strategy.mean_reversion import mean_reversion_candidates
from arsmr.strategy.momentum import momentum_candidates
from arsmr.strategy.selector import allocate_slots


@dataclass(frozen=True)
class Signal:
    asof: str
    symbol: str
    strategy: str
    score: float
    p_outperform: float
    exp_excess: float
    ref_price: float
    stop_price: float
    dollar_vol_20: float
    regime: str

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class ExitDecision:
    symbol: str
    reason: str


class SignalGenerator:
    def __init__(self, settings: Settings):
        self.s = settings

    def entries(self, features_asof: pd.DataFrame, ml_asof: pd.DataFrame, regime: RegimeState,
                slots_available: int, held: set[str]) -> list[Signal]:
        """features_asof / ml_asof: one date, indexed by symbol."""
        slots = allocate_slots(regime, slots_available)
        f = features_asof.join(ml_asof, how="left")
        f = f[~f.index.isin(held)]
        f = f[f["score"].notna() & (f["exp_excess"] > self.s.ml.min_exp_excess)]   # sanity floor only

        signals: list[Signal] = []
        pools = {
            "momentum": momentum_candidates(f, self.s.universe, self.s.momentum),
            "mean_reversion": mean_reversion_candidates(f, self.s.universe, self.s.mean_reversion),
        }
        used: set[str] = set()
        for strat, pool in pools.items():
            pool = pool[~pool.index.isin(used)].sort_values("score", ascending=False).head(slots[strat])
            for sym, row in pool.iterrows():
                stop = row["close"] * (1 - self.s.risk.stop_atr_mult * row["atr14_pct"])
                signals.append(Signal(
                    asof=str(regime.asof.date()), symbol=sym, strategy=strat, score=float(row["score"]),
                    p_outperform=float(row["p_outperform"]), exp_excess=float(row["exp_excess"]),
                    ref_price=float(row["close"]), stop_price=float(stop),
                    dollar_vol_20=float(row["dollar_vol_20"]), regime=regime.regime.value))
                used.add(sym)
        return sorted(signals, key=lambda s: s.score, reverse=True)

    def exits(self, positions_meta: dict[str, dict], features_asof: pd.DataFrame,
              regime: RegimeState) -> list[ExitDecision]:
        out: list[ExitDecision] = []
        asof = regime.asof.date()
        for sym, meta in positions_meta.items():
            days_held = int(np.busday_count(pd.Timestamp(meta["entry_date"]).date(), asof))
            row = features_asof.loc[sym] if sym in features_asof.index else None
            reason = None
            if regime.regime == Regime.BEARISH:
                reason = "regime_bearish"
            elif days_held >= self.s.risk.max_holding_days:
                reason = "time_stop"
            elif row is not None:
                if row["close"] <= meta["stop_price"]:
                    reason = "stop_breached_at_close"
                elif meta["strategy"] == "momentum" and row["dist_sma50"] < 0:
                    reason = "momentum_trend_break"
                elif meta["strategy"] == "mean_reversion" and (
                        row["rsi14"] >= self.s.mean_reversion.exit_rsi or row["dist_sma20"] >= 0):
                    reason = "mean_reversion_target"
            if reason:
                out.append(ExitDecision(sym, reason))
        return out
