"""PPO reward shaping (experimental; research-only).

reward_t = portfolio_return_t - lam_risk * risk_t - lam_dd * drawdown_t - costs_t
"""
from __future__ import annotations


def reward(ret: float, risk: float, drawdown: float, costs: float,
           lam_risk: float = 0.5, lam_dd: float = 1.0) -> float:
    return ret - lam_risk * risk - lam_dd * max(drawdown, 0.0) - costs
