"""Strategy A: momentum continuation candidate filter.

Filters are research starting points (NOT optimised). The ML model, not this
filter, decides final ranking among the survivors.
"""
from __future__ import annotations

import pandas as pd

from arsmr.config import MomentumConfig, UniverseConfig


def momentum_candidates(f: pd.DataFrame, uni: UniverseConfig, cfg: MomentumConfig) -> pd.DataFrame:
    """f: cross-section for one date, indexed by symbol."""
    m = (
        (f["close"] > uni.min_price)
        & (f["dollar_vol_20"] > uni.min_dollar_volume_20d)
        & (f["dist_sma50"] > 0)
        & (f["ret_63"] > 0)
        & (f["rel_ret_63"] > 0)                    # outperforming SPY
        & (f["vol_20d"] <= cfg.max_vol_20d)
    )
    if cfg.require_positive_20d:
        m &= f["ret_20"] > 0
    out = f[m.fillna(False)]
    return out.nlargest(cfg.top_n, "mom_score")
