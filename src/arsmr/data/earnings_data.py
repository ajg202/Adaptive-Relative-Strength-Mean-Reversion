"""Earnings-event data providers.

The provider records when this application observed each value. This is
deliberately conservative: a current Yahoo Finance download must not be
treated as information that was available years ago in a historical backtest.

Install the optional dependency with:
    pip install yfinance
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import date, datetime, timezone
from pathlib import Path
import time

import pandas as pd

EARNINGS_COLUMNS = [
    "symbol",
    "earnings_date",
    "expected_eps",
    "actual_eps",
    "observed_at",
    "estimate_available_date",
    "actual_available_date",
    "source",
]

class EarningsDataProvider(ABC):
    @abstractmethod
    def get_earnings_events(
        self, symbols: list[str], limit: int = 100
    ) -> pd.DataFrame:
        """Return standardized historical and upcoming earnings events."""
        raise NotImplementedError


class YFinanceEarningsProvider(EarningsDataProvider):
    """Unofficial Yahoo Finance earnings-calendar provider.

    For upcoming events, `estimate_available_date` is the date this
    application fetched the estimate. For historical events, Yahoo's
    event-level EPS estimate is assigned the announcement date as an
    approximation of when that consensus was available. This is NOT a
    verified point-in-time consensus history and may contain revisions.

    `actual_available_date` is conservatively approximated as the next
    business day after the announcement date when reported EPS is present.
    This is a date-level assumption, not an exact release timestamp.

    For genuine historical point-in-time estimates, use a vendor that
    supplies timestamped consensus-estimate history and announcement times.
    """

    def __init__(self, request_delay: float = 0.15) -> None:
        self.request_delay = max(0.0, float(request_delay))

    @staticmethod
    def _date_only(value) -> date | None:
        if pd.isna(value):
            return None
        ts = pd.Timestamp(value)
        if ts.tzinfo is not None:
            ts = ts.tz_convert("America/New_York").tz_localize(None)
        return ts.date()

    def get_earnings_events(
        self, symbols: list[str], limit: int = 100
    ) -> pd.DataFrame:
        import yfinance as yf

        fetched_at = datetime.now(timezone.utc)
        available_date = fetched_at.date()
        rows: list[dict] = []

        for symbol in dict.fromkeys(str(s).strip().upper() for s in symbols):
            if not symbol:
                continue
            try:
                events = yf.Ticker(symbol).get_earnings_dates(limit=limit)
                if events is None or events.empty:
                    time.sleep(self.request_delay)
                    continue

                normalized = {
                    str(col).strip().lower().replace(" ", "_"): col
                    for col in events.columns
                }
                estimate_col = normalized.get("eps_estimate")
                actual_col = normalized.get("reported_eps")

                for event_date, row in events.iterrows():
                    earnings_date = self._date_only(event_date)
                    if earnings_date is None:
                        continue

                    expected = (
                        pd.to_numeric(pd.Series([row[estimate_col]]), errors="coerce").iloc[0]
                        if estimate_col is not None else float("nan")
                    )
                    actual = (
                        pd.to_numeric(pd.Series([row[actual_col]]), errors="coerce").iloc[0]
                        if actual_col is not None else float("nan")
                    )

                    is_historical = earnings_date < available_date
                    rows.append({
                        "symbol": symbol,
                        "earnings_date": earnings_date,
                        "expected_eps": expected,
                        "actual_eps": actual,
                        "observed_at": fetched_at.isoformat(),
                        # Historical Yahoo event estimates are assigned the
                        # event date as a proxy, not a verified estimate timestamp.
                        "estimate_available_date": (
                            earnings_date if is_historical else available_date
                        ),
                        "actual_available_date": (
                            pd.Timestamp(earnings_date) + pd.offsets.BDay(1)
                            if pd.notna(actual) else pd.NaT
                        ),
                        "source": "Yahoo Finance",
                    })
            except Exception as exc:
                # Preserve the ticker and error in a separate status file/log
                # at the calling layer; one failed ticker should not stop all.
                rows.append({
                    "symbol": symbol,
                    "earnings_date": None,
                    "expected_eps": float("nan"),
                    "actual_eps": float("nan"),
                    "observed_at": fetched_at.isoformat(),
                    "estimate_available_date": None,
                    "actual_available_date": None,
                    "source": f"Yahoo Finance error: {type(exc).__name__}: {exc}",
                })
            finally:
                time.sleep(self.request_delay)

        if not rows:
            return pd.DataFrame(columns=EARNINGS_COLUMNS)

        result = pd.DataFrame(rows, columns=EARNINGS_COLUMNS)
        result["earnings_date"] = pd.to_datetime(
            result["earnings_date"], errors="coerce"
        )
        result["estimate_available_date"] = pd.to_datetime(
            result["estimate_available_date"], errors="coerce"
        )
        result["actual_available_date"] = pd.to_datetime(
            result["actual_available_date"], errors="coerce"
        )
        result["observed_at"] = pd.to_datetime(
            result["observed_at"], utc=True, errors="coerce"
        )
        return result.sort_values(
            ["symbol", "earnings_date"], na_position="last"
        ).reset_index(drop=True)


def save_earnings_events(
    events: pd.DataFrame, path: str | Path = "earnings_history.csv"
) -> None:
    """Save standardized earnings events without discarding observation dates."""
    missing = set(EARNINGS_COLUMNS) - set(events.columns)
    if missing:
        raise ValueError(f"Earnings data missing columns: {sorted(missing)}")
    events[EARNINGS_COLUMNS].to_csv(path, index=False)


def load_earnings_events(
    path: str | Path = "earnings_history.csv"
) -> pd.DataFrame:
    """Load earnings events and restore date/timestamp columns."""
    df = pd.read_csv(path)
    missing = set(EARNINGS_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Earnings file missing columns: {sorted(missing)}")
    for col in ("earnings_date", "estimate_available_date", "actual_available_date"):
        df[col] = pd.to_datetime(df[col], errors="coerce")
    df["observed_at"] = pd.to_datetime(df["observed_at"], utc=True, errors="coerce")
    df["expected_eps"] = pd.to_numeric(df["expected_eps"], errors="coerce")
    df["actual_eps"] = pd.to_numeric(df["actual_eps"], errors="coerce")
    return df
