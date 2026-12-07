"""Feature engineering: technical + statistical indicators.

RULE: every feature at date t may use data up to and including the close of t,
and nothing later. tests/test_no_lookahead.py enforces this by recomputing on
truncated history and demanding identical values.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from arsmr.config import MomentumConfig
from arsmr.data.market_data import Panels

# Columns fed to the ML models (order matters for saved models)
FEATURE_COLS = [
    "ret_1", "ret_5", "ret_10", "ret_20", "ret_63", "ret_126",
    "rel_ret_20", "rel_ret_63", "rel_ret_126", "mom_score",
    "dist_sma20", "dist_sma50", "dist_sma200", "rsi14", "vol_20d", "atr14_pct",
    "log_dollar_vol_20", "vol_ratio_5_20", "dd_from_high_126",
    "mom_score_rank", "rel_ret_20_rank", "vol_20d_rank", "rsi14_rank",
]
# Market-level columns (mkt_*) are still computed in build_features() but are deliberately NOT model inputs:
# they are identical for every stock on a given day, so in a cross-sectional ranking model they can only
# identify the DATE (letting trees memorise time periods). Market context is the regime detector's job.


def _rsi(close: pd.DataFrame, n: int = 14) -> pd.DataFrame:
    d = close.diff()
    up, down = d.clip(lower=0), (-d).clip(lower=0)
    ru = up.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    rd = down.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    return 100 - 100 / (1 + ru / rd)


def _long(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    out = {}
    for name, df in frames.items():
        s = df.unstack()                       # index: (symbol, date)
        out[name] = s
    long = pd.DataFrame(out)
    long.index = long.index.set_names(["symbol", "date"])
    return long.swaplevel().sort_index()


def build_features(p: Panels, benchmark: str, mom: MomentumConfig | None = None) -> pd.DataFrame:
    """Returns long DataFrame indexed (date, symbol). Benchmark is excluded from rows."""
    mom = mom or MomentumConfig()
    close, high, low, vol = p.close, p.high, p.low, p.volume
    bench = close[benchmark]
    stocks = [c for c in close.columns if c != benchmark]
    close, high, low, vol = close[stocks], high[stocks], low[stocks], vol[stocks]

    f: dict[str, pd.DataFrame] = {}
    for n in (1, 5, 10, 20, 63, 126):
        f[f"ret_{n}"] = close.pct_change(n)
    for n in (20, 63, 126):
        f[f"rel_ret_{n}"] = f[f"ret_{n}"].sub(bench.pct_change(n), axis=0)
    f["mom_score"] = mom.w20 * f["rel_ret_20"] + mom.w63 * f["rel_ret_63"] + mom.w126 * f["rel_ret_126"]

    for n in (20, 50, 200):
        f[f"dist_sma{n}"] = close / close.rolling(n).mean() - 1
    f["rsi14"] = _rsi(close)
    daily = close.pct_change()
    f["vol_20d"] = daily.rolling(20).std() * np.sqrt(252)
    prev = close.shift(1)
    tr = np.maximum(np.maximum(high - low, (high - prev).abs()), (low - prev).abs())
    f["atr14_pct"] = tr.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean() / close
    dollar_vol = (close * vol).rolling(20).mean()
    f["dollar_vol_20"] = dollar_vol
    f["log_dollar_vol_20"] = np.log1p(dollar_vol)
    f["vol_ratio_5_20"] = vol.rolling(5).mean() / vol.rolling(20).mean()
    f["dd_from_high_126"] = close / close.rolling(126).max() - 1
    f["close"] = close

    long = _long(f)

    # cross-sectional ranks (percentile within each day's universe)
    for src in ("mom_score", "rel_ret_20", "vol_20d", "rsi14"):
        long[f"{src}_rank"] = long.groupby(level="date")[src].rank(pct=True)

    # market-level context (identical for every stock on a date)
    breadth = (close > close.rolling(50).mean()).where(close.rolling(50).mean().notna()).mean(axis=1)
    mkt = pd.DataFrame({
        "mkt_ret_20": bench.pct_change(20),
        "mkt_vol_20": bench.pct_change().rolling(20).std() * np.sqrt(252),
        "mkt_breadth_50": breadth,
        "mkt_dist_sma200": bench / bench.rolling(200).mean() - 1,
    })
    dates = long.index.get_level_values("date")
    for c in mkt.columns:
        long[c] = mkt[c].reindex(dates).to_numpy()
    return long


def market_context(p: Panels, benchmark: str) -> tuple[pd.Series, pd.Series]:
    """(benchmark close, breadth_50) used by the regime detector."""
    close = p.close
    stocks = [c for c in close.columns if c != benchmark]
    ma = close[stocks].rolling(50).mean()
    breadth = (close[stocks] > ma).where(ma.notna()).mean(axis=1)
    return close[benchmark], breadth
