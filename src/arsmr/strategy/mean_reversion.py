"""Strategy B: buy temporary weakness inside an intact long-term uptrend."""
from __future__ import annotations

import pandas as pd

from arsmr.config import MeanReversionConfig, UniverseConfig


def mean_reversion_candidates(f: pd.DataFrame, uni: UniverseConfig, cfg: MeanReversionConfig) -> pd.DataFrame:
    m = (
        (f["close"] > uni.min_price)
        & (f["dollar_vol_20"] > uni.min_dollar_volume_20d)
        & (f["dist_sma200"] > 0)                          # long-term trend intact
        & (f["rsi14"] <= cfg.rsi_max)                     # oversold
        & (f["dist_sma20"] <= cfg.dev_sma20_max)          # stretched below 20d mean
        & (f["vol_ratio_5_20"] <= cfg.max_volume_ratio_5_20)  # selling pressure fading
        & (f["dd_from_high_126"] >= cfg.max_drawdown_from_high)  # not a falling knife
    )
    out = f[m.fillna(False)]
    # most oversold first; ML re-ranks afterwards
    return out.nsmallest(cfg.top_n, "rsi14")
