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
    """Free historical data provider.

    Research use only. Yahoo Finance can revise historical data and
    is not a production-grade point-in-time data source.
    """

    def get_daily_bars(
        self,
        symbols: list[str],
        start: date,
        end: date,
    ) -> pd.DataFrame:
        import yfinance as yf

        if not symbols:
            return pd.DataFrame(columns=BAR_COLUMNS)

        raw = yf.download(
            tickers=symbols,
            start=str(start),
            end=str(end),
            auto_adjust=True,
            group_by="ticker",
            progress=False,
            threads=True,
        )

        if raw is None or raw.empty:
            return pd.DataFrame(columns=BAR_COLUMNS)

        frames = []

        for symbol in symbols:
            try:
                if isinstance(raw.columns, pd.MultiIndex):
                    levels = [
                        raw.columns.get_level_values(i)
                        for i in range(raw.columns.nlevels)
                    ]

                    matching_level = next(
                        (
                            i for i, level in enumerate(levels)
                            if symbol in level
                        ),
                        None,
                    )

                    if matching_level is not None:
                        df = raw.xs(
                            symbol,
                            axis=1,
                            level=matching_level,
                        ).copy()
                    elif len(symbols) == 1:
                        df = raw.copy()
                    else:
                        continue
                else:
                    if len(symbols) != 1:
                        continue
                    df = raw.copy()

                df = df.dropna(how="all")

                if df.empty:
                    continue

                df.columns = [
                    str(col).lower().replace(" ", "_")
                    for col in df.columns
                ]

                required = [
                    "open", "high", "low", "close", "volume"
                ]

                if not all(col in df.columns for col in required):
                    continue

                df = df[required].copy()
                df = df.rename_axis("date").reset_index()
                df["symbol"] = symbol

                frames.append(df[BAR_COLUMNS])

            except (KeyError, ValueError, TypeError):
                continue

        if not frames:
            return pd.DataFrame(columns=BAR_COLUMNS)

        out = pd.concat(frames, ignore_index=True)

        out["date"] = (
            pd.to_datetime(out["date"], utc=True)
            .dt.tz_convert(None)
        )

        for col in ["open", "high", "low", "close", "volume"]:
            out[col] = pd.to_numeric(out[col], errors="coerce")

        out = out.dropna(subset=["date", "symbol", "close"])

        out = out.sort_values(
            ["symbol", "date"]
        ).reset_index(drop=True)

        if out.duplicated(["date", "symbol"]).any():
            raise ValueError(
                "Duplicate date/symbol rows returned by market data provider."
            )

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
