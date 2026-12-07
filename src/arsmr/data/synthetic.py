"""Synthetic market generator for offline demos and tests ONLY.

It embeds a weak, slow-moving per-stock drift so momentum-style features have
*some* signal by construction. Results on this data prove the plumbing works;
they say NOTHING about real-market profitability.
"""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from arsmr.data.market_data import BAR_COLUMNS, MarketDataProvider


class SyntheticProvider(MarketDataProvider):
    def __init__(self, n_stocks: int = 60, n_days: int = 1500, seed: int = 7,
                 end: str = "2026-11-27", benchmark: str = "SPY"):
        self.n_stocks, self.n_days, self.seed, self.end, self.benchmark = n_stocks, n_days, seed, end, benchmark
        self.symbols = [f"S{i:03d}" for i in range(n_stocks)]

    def _generate(self) -> pd.DataFrame:
        rng = np.random.default_rng(self.seed)
        dates = pd.bdate_range(end=self.end, periods=self.n_days)
        T, N = len(dates), self.n_stocks

        # Market with persistent regimes (bull / chop / bear, each with its own drift & vol)
        states = np.zeros(T, dtype=int)
        for t in range(1, T):
            states[t] = states[t - 1] if rng.random() > 0.01 else rng.integers(0, 3)
        mu = np.array([0.0006, 0.0000, -0.0008])[states]
        sig = np.array([0.008, 0.010, 0.018])[states]
        mkt = mu + sig * rng.standard_normal(T)

        beta = rng.uniform(0.6, 1.5, N)
        alpha = np.zeros((T, N))
        for t in range(1, T):
            alpha[t] = 0.985 * alpha[t - 1] + 0.0003 * rng.standard_normal(N)
        idio = 0.013 * rng.standard_normal((T, N))
        rets = mkt[:, None] * beta + alpha + idio

        rows = []
        def build(sym: str, r: np.ndarray, start_px: float, base_vol: float) -> None:
            close = start_px * np.exp(np.cumsum(r))
            prev = np.concatenate([[close[0]], close[:-1]])
            open_ = prev * (1 + 0.002 * rng.standard_normal(T))
            hi = np.maximum(open_, close) * (1 + np.abs(0.004 * rng.standard_normal(T)))
            lo = np.minimum(open_, close) * (1 - np.abs(0.004 * rng.standard_normal(T)))
            vol = base_vol * np.exp(0.3 * rng.standard_normal(T))
            rows.append(pd.DataFrame({"date": dates, "symbol": sym, "open": open_, "high": hi,
                                      "low": lo, "close": close, "volume": vol}))
        build(self.benchmark, mkt, 300.0, 6e7)
        for i, s in enumerate(self.symbols):
            build(s, rets[:, i], rng.uniform(20, 200), rng.uniform(3e5, 5e6))
        return pd.concat(rows, ignore_index=True)[BAR_COLUMNS]

    def get_daily_bars(self, symbols: list[str], start: date, end: date) -> pd.DataFrame:
        bars = self._generate()
        keep = set(symbols) | {self.benchmark}
        m = (bars["symbol"].isin(keep)) & (bars["date"] >= pd.Timestamp(start)) & (bars["date"] <= pd.Timestamp(end))
        return bars.loc[m].reset_index(drop=True)
