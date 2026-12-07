"""Market data: retrieve historical/current daily bars.

Long-format contract (every provider returns this):
    columns = [date, symbol, open, high, low, close, volume]
Prices must be split- and dividend-ADJUSTED. Vendors differ in quality; this is
the single most common hidden source of bad backtests, so swap providers behind
this interface and compare.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import date

import pandas as pd

BAR_COLUMNS = ["date", "symbol", "open", "high", "low", "close", "volume"]


class MarketDataProvider(ABC):
    @abstractmethod
    def get_daily_bars(self, symbols: list[str], start: date, end: date) -> pd.DataFrame: ...


class YFinanceProvider(MarketDataProvider):
    """Free, convenient, and NOT production-grade (silent revisions, outages).
    Fine for research and paper trading."""

    def get_daily_bars(self, symbols: list[str], start: date, end: date) -> pd.DataFrame:
        import yfinance as yf  # optional dependency

        raw = yf.download(symbols, start=str(start), end=str(end), auto_adjust=True,
                          group_by="ticker", progress=False, threads=True)
        frames = []
        for s in symbols:
            try:
                df = raw[s].copy() if len(symbols) > 1 else raw.copy()
            except KeyError:
                continue
            df = df.dropna(how="all")
            if df.empty:
                continue
            df.columns = [str(c).lower() for c in df.columns]
            df = df.rename_axis("date").reset_index()
            df["symbol"] = s
            frames.append(df[BAR_COLUMNS])
        if not frames:
            return pd.DataFrame(columns=BAR_COLUMNS)
        out = pd.concat(frames, ignore_index=True)
        out["date"] = pd.to_datetime(out["date"]).dt.tz_localize(None)
        return out


@dataclass
class Panels:
    """Wide (date x symbol) frames; the natural shape for cross-sectional maths."""
    open: pd.DataFrame
    high: pd.DataFrame
    low: pd.DataFrame
    close: pd.DataFrame
    volume: pd.DataFrame

    @classmethod
    def from_bars(cls, bars: pd.DataFrame) -> "Panels":
        def piv(col: str) -> pd.DataFrame:
            w = bars.pivot(index="date", columns="symbol", values=col).sort_index()
            w.index.name, w.columns.name = "date", "symbol"
            return w
        return cls(*(piv(c) for c in ["open", "high", "low", "close", "volume"]))

    def truncate(self, last_date: pd.Timestamp) -> "Panels":
        return Panels(*(getattr(self, f).loc[:last_date] for f in ["open", "high", "low", "close", "volume"]))

    @property
    def symbols(self) -> list[str]:
        return list(self.close.columns)
