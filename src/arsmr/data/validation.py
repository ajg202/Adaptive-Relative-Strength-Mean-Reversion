"""Data validation: catch missing, stale, or incorrect data BEFORE it reaches a model.

Two severities:
  * symbol-level  -> that symbol is excluded from today's run
  * fatal         -> the whole run must not place new entries (e.g. benchmark stale)
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from arsmr.config import ValidationConfig


@dataclass
class Issue:
    symbol: str
    code: str
    detail: str
    fatal: bool = False


@dataclass
class ValidationReport:
    issues: list[Issue] = field(default_factory=list)
    excluded: set[str] = field(default_factory=set)

    @property
    def fatal(self) -> bool:
        return any(i.fatal for i in self.issues)

    def add(self, symbol: str, code: str, detail: str, fatal: bool = False) -> None:
        self.issues.append(Issue(symbol, code, detail, fatal))
        if not fatal:
            self.excluded.add(symbol)

    def summary(self) -> str:
        if not self.issues:
            return "data OK"
        codes: dict[str, int] = {}
        for i in self.issues:
            codes[i.code] = codes.get(i.code, 0) + 1
        return f"fatal={self.fatal}; excluded={len(self.excluded)}; issues={codes}"


REQUIRED = ["date", "symbol", "open", "high", "low", "close", "volume"]


def validate_bars(bars: pd.DataFrame, asof: pd.Timestamp, benchmark: str,
                  cfg: ValidationConfig) -> ValidationReport:
    rep = ValidationReport()
    missing_cols = [c for c in REQUIRED if c not in bars.columns]
    if missing_cols:
        rep.add("*", "schema", f"missing columns {missing_cols}", fatal=True)
        return rep
    if bars.empty:
        rep.add("*", "empty", "no data returned", fatal=True)
        return rep

    symbols = bars["symbol"].unique()
    if benchmark not in symbols:
        rep.add(benchmark, "benchmark_missing", "benchmark has no data", fatal=True)

    n_stale = 0
    for sym, df in bars.groupby("symbol"):
        df = df.sort_values("date")
        # duplicates
        if df["date"].duplicated().any():
            rep.add(sym, "duplicate_dates", "duplicate bars", fatal=(sym == benchmark))
            continue
        # NaNs / non-positive prices
        px = df[["open", "high", "low", "close"]]
        if px.isna().any().any() or (px <= 0).any().any():
            rep.add(sym, "bad_prices", "NaN or non-positive price", fatal=(sym == benchmark))
            continue
        # OHLC consistency (small tolerance for adjusted-data rounding)
        tol = 1e-6
        bad = (df["high"] < df["low"] - tol) | (df["close"] > df["high"] * (1 + 1e-3)) | (df["close"] < df["low"] * (1 - 1e-3))
        if bad.any():
            rep.add(sym, "ohlc_inconsistent", f"{int(bad.sum())} inconsistent bars", fatal=(sym == benchmark))
            continue
        # staleness (business days between last bar and asof)
        last = df["date"].iloc[-1]
        lag = int(np.busday_count(last.date(), asof.date()))
        if lag > cfg.max_staleness_bdays:
            n_stale += 1
            rep.add(sym, "stale", f"last bar {last.date()} is {lag} bdays old", fatal=(sym == benchmark))
            continue
        # insufficient history
        if len(df) < cfg.min_history_bars:
            rep.add(sym, "short_history", f"{len(df)} bars", fatal=False)
            continue
        # suspicious jumps (unadjusted split?)
        r = df["close"].pct_change().abs()
        if (r > cfg.max_abs_daily_return).any():
            rep.add(sym, "suspicious_jump", f"max |ret|={r.max():.0%}", fatal=(sym == benchmark))
            continue
        # gaps in the calendar
        gaps = np.busday_count(df["date"].values.astype("datetime64[D]")[:-1],
                               df["date"].values.astype("datetime64[D]")[1:])
        if gaps.size and gaps.max() > cfg.max_gap_bdays:
            rep.add(sym, "gap", f"gap of {int(gaps.max())} bdays", fatal=(sym == benchmark))
            continue
        # zero-volume
        if (df["volume"].tail(60) <= 0).mean() > cfg.max_zero_volume_fraction:
            rep.add(sym, "zero_volume", "too many zero-volume days", fatal=False)

    if len(symbols) and n_stale / len(symbols) > cfg.max_stale_fraction:
        rep.add("*", "mass_staleness", f"{n_stale}/{len(symbols)} symbols stale (vendor outage?)", fatal=True)
    return rep
