"""Promotion gate: the ONLY path from research to production."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Evidence:
    oos_sharpe: float
    baseline_oos_sharpe: float           # the incumbent (XGBoost+rules) on the SAME unseen period
    oos_max_drawdown: float
    n_oos_trades: int
    paper_trading_days: int
    paper_sharpe: float
    beats_baseline_after_costs: bool


def can_promote(e: Evidence) -> tuple[bool, list[str]]:
    fails = []
    if not e.beats_baseline_after_costs: fails.append("does not beat incumbent after costs")
    if e.oos_sharpe <= e.baseline_oos_sharpe: fails.append("OOS Sharpe <= incumbent")
    if e.n_oos_trades < 200: fails.append("too few OOS trades to trust")
    if e.oos_max_drawdown < -0.20: fails.append("OOS drawdown worse than -20%")
    if e.paper_trading_days < 60: fails.append("fewer than 60 days of paper trading")
    if e.paper_sharpe <= 0: fails.append("paper Sharpe not positive")
    return (not fails), fails
