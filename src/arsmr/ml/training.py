"""Training workflow: bars -> validate -> features/labels -> walk-forward evaluation -> final fit."""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

from arsmr.config import Settings
from arsmr.data.market_data import MarketDataProvider, Panels
from arsmr.data.validation import validate_bars
from arsmr.features.engineering import build_features
from arsmr.ml.engine import MLEngine
from arsmr.ml.evaluation import walk_forward_evaluate
from arsmr.ml.labels import make_labels


def apply_membership(df: pd.DataFrame, membership: dict | None) -> pd.DataFrame:
    """Drop rows dated BEFORE a symbol joined the index. Removes the 'added after it already surged'
    half of survivorship bias. (Stocks that were REMOVED/delisted are still missing: needs paid data.)"""
    if not membership:
        return df
    dates = np.asarray(df.index.get_level_values("date"))
    added = pd.to_datetime(pd.Series(df.index.get_level_values("symbol")).map(membership)).to_numpy()
    keep = pd.isna(added) | (dates >= added)
    return df[keep]


def train_model(provider: MarketDataProvider, symbols: list[str], s: Settings, end: date,
                years: float = 6.0, engine_kwargs: dict | None = None,
                evaluate: bool = True, membership: dict | None = None,
                max_train_days: int | None = None,
                earnings: pd.DataFrame | None = None) -> tuple[MLEngine, dict]:
    bm = s.universe.benchmark
    bars = provider.get_daily_bars(symbols + [bm], end - timedelta(days=int(365 * years)), end)
    rep = validate_bars(bars, bars["date"].max(), bm, s.validation)
    if rep.fatal:
        raise RuntimeError(f"Refusing to train on bad data: {rep.summary()}")
    bars = bars[~bars["symbol"].isin(rep.excluded)]
    panels = Panels.from_bars(bars)
    for symbol, date_str in [
        ("KHC", "2015-07-06"),
        ("FTV", "2016-07-01"),
        ("FTV", "2016-07-05"),
        ("HWM", "2016-10-31"),
        ("VLTO", "2023-10-03"),
    ]:
        dt = pd.Timestamp(date_str)

        print(f"\n{symbol} on {dt.date()}")

        if symbol in panels.close.columns:
            print(panels.close.loc[
                panels.close.index == dt, symbol
            ])
        else:
            print("Symbol not found in price panel")
    X = build_features(panels, bm, s.momentum, earnings=earnings)
    y = make_labels(panels, bm, s.ml.horizon, s.ml.round_trip_cost_bps)
    n_before = len(X)
    X, y = apply_membership(X, membership), apply_membership(y, membership)
    removed = n_before - len(X)
    metrics: dict = {"survivorship_filter_active": bool(membership) and removed > 0,
                     "membership_symbols_with_dates": len(membership or {}),
                     "membership_rows_removed": removed, "data": rep.summary(), "n_symbols": len(panels.symbols) - 1}
    if evaluate:
        _, m = walk_forward_evaluate(X, y, s.ml, engine_kwargs, settings=s, max_train_days=max_train_days)
        metrics.update(m)
    eng = MLEngine(**(engine_kwargs or {})).fit(X, y["y_clf"], y["y_reg"])
    return eng, metrics
