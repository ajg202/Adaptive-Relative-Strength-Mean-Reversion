"""Portfolio optimizer v1: greedy, risk-budgeted selection and sizing.

Honest label: this is NOT a mean-variance optimizer. It is a transparent
heuristic that (a) walks candidates best-score-first, (b) rejects names too
correlated with what we already hold, and (c) sizes each by fixed fractional
risk to its stop, scaled by the regime's exposure multiplier.
Upgrade path: replace `optimize` with a cvxpy convex program using the same
inputs/outputs; the rest of the system doesn't change.
"""
from __future__ import annotations

import math

import pandas as pd

from arsmr.config import RiskConfig
from arsmr.regime.rules import RegimeState
from arsmr.risk.engine import OrderIntent, PortfolioState
from arsmr.strategy.signals import Signal


def optimize(signals: list[Signal], state: PortfolioState, regime: RegimeState,
             returns_60d: pd.DataFrame, cfg: RiskConfig) -> list[OrderIntent]:
    """returns_60d: last ~60 daily returns (date x symbol) for correlation screening."""
    if not regime.allow_new_longs:
        return []
    corr = returns_60d.corr() if not returns_60d.empty else pd.DataFrame()
    held_or_chosen = list(state.positions)
    gross_budget = cfg.max_gross_exposure * regime.exposure_multiplier * state.equity
    gross_used = state.gross
    slots = cfg.max_positions - len(state.positions)
    risk_dollars = state.equity * cfg.risk_per_trade * regime.exposure_multiplier

    intents: list[OrderIntent] = []
    for s in signals:                                   # already sorted best-first
        if len(intents) >= slots:
            break
        if (s.symbol in corr.index and
                any(h in corr.columns and corr.loc[s.symbol, h] > cfg.max_pair_correlation for h in held_or_chosen)):
            continue
        per_share_risk = s.ref_price - s.stop_price
        if per_share_risk <= 0:
            continue
        qty = math.floor(risk_dollars / per_share_risk)
        qty = min(qty, math.floor(cfg.max_position_weight * state.equity / s.ref_price),
                  math.floor((gross_budget - gross_used) / s.ref_price))
        if qty < 1:
            continue
        gross_used += qty * s.ref_price
        held_or_chosen.append(s.symbol)
        intents.append(OrderIntent(s.symbol, "buy", qty, s.ref_price, s.stop_price, s.strategy,
                                   s.dollar_vol_20, f"score={s.score:.3f} p={s.p_outperform:.2f}", s.asof))
    return intents
