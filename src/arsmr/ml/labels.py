"""Label construction.

Timeline that matches how the live system actually trades:
    decide at close of day t  ->  enter at OPEN of t+1  ->  exit at OPEN of t+1+h
Label = stock return minus benchmark return over that exact window, minus costs.
Using next-open entry (not same-day close) removes an unrealistic fill assumption.
"""
from __future__ import annotations

import pandas as pd

from arsmr.data.market_data import Panels


def make_labels(p: Panels, benchmark: str, horizon: int, round_trip_cost_bps: float) -> pd.DataFrame:
    entry = p.open.shift(-1)
    exit_ = p.open.shift(-(1 + horizon))
    gross = exit_ / entry - 1
    excess = gross.sub(gross[benchmark], axis=0) - round_trip_cost_bps / 1e4
    excess = excess.drop(columns=[benchmark])
    s = excess.unstack()
    out = pd.DataFrame({"y_reg": s})
    out.index = out.index.set_names(["symbol", "date"])
    out = out.swaplevel().sort_index()
    out["y_clf"] = (out["y_reg"] > 0).astype(float).where(out["y_reg"].notna())
    return out
