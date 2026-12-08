
"""Build the current S&P 500 universe and earnings datasets.

Outputs:
    universe.csv:
        One row per current S&P 500 constituent, including its date added,
        next earnings date, expected EPS, and latest reported EPS.

    earnings_history.csv:
        One row per historical or upcoming earnings announcement, including
        announcement date, consensus EPS estimate, and actual reported EPS.

Usage:
    pip install lxml yfinance
    python scripts/build_universe.py

Important:
    Yahoo Finance data is unofficial and may be incomplete or revised.
    Current S&P 500 constituents are survivorship-biased.
    Earnings estimates are not guaranteed to be point-in-time historical
    consensus estimates.
"""

import io
import time
import urllib.request
from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd
import yfinance as yf


URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"

UNIVERSE_COLUMNS = [
    "symbol",
    "date_added",
    "next_earnings_date",
    "expected_eps",
    "last_reported_date",
    "actual_eps",
    "earnings_data_status",
]

EARNINGS_COLUMNS = [
    "symbol",
    "earnings_date",
    "expected_eps",
    "actual_eps",
    "event_type",
    "source",
    "fetched_at",
]


def get_sp500_constituents() -> list[dict]:
    """Retrieve current S&P 500 constituents and their addition dates."""

    req = urllib.request.Request(
        URL,
        headers={"User-Agent": "Mozilla/5.0"},
    )

    with urllib.request.urlopen(req, timeout=30) as response:
        html = response.read().decode("utf-8")

    table = pd.read_html(io.StringIO(html))[0]

    date_col = next(
        (
            col for col in table.columns
            if "date" in str(col).lower()
            and "add" in str(col).lower()
        ),
        None,
    )

    symbols = table["Symbol"].astype(str).str.strip()
    symbols = symbols.str.replace(".", "-", regex=False)

    if date_col:
        dates_added = (
            table[date_col]
            .astype(str)
            .str.extract(r"(\d{4}-\d{2}-\d{2})")[0]
            .fillna("")
        )
    else:
        dates_added = pd.Series("", index=table.index)

    constituents = []

    for symbol, added in zip(symbols, dates_added):
        if symbol == "SPY":
            continue

        constituents.append({
            "symbol": symbol,
            "date_added": added,
        })

    return sorted(constituents, key=lambda x: x["symbol"])


def get_earnings(symbol: str) -> pd.DataFrame:
    """Retrieve historical and upcoming earnings events for one ticker."""

    ticker = yf.Ticker(symbol)

    # Includes recent historical and upcoming earnings events.
    events = ticker.get_earnings_dates(limit=100)

    if events is None or events.empty:
        return pd.DataFrame(columns=EARNINGS_COLUMNS)

    events = events.copy()

    # Normalize provider column names.
    events.columns = [
        str(col).strip().lower().replace(" ", "_")
        for col in events.columns
    ]

    events.index = pd.to_datetime(events.index).date
    events.index.name = "earnings_date"

    # Ignore earnings calls and shareholder meetings if present.
    if "event_type" in events.columns:
        earnings_only = events[
            events["event_type"].astype(str).str.lower() == "earnings"
        ]
        if not earnings_only.empty:
            events = earnings_only

    estimate_col = "eps_estimate"
    actual_col = "reported_eps"

    if estimate_col not in events.columns:
        events[estimate_col] = float("nan")

    if actual_col not in events.columns:
        events[actual_col] = float("nan")

    if "event_type" not in events.columns:
        events["event_type"] = "Earnings"

    events[estimate_col] = pd.to_numeric(
        events[estimate_col], errors="coerce"
    )

    events[actual_col] = pd.to_numeric(
        events[actual_col], errors="coerce"
    )

    events = events.reset_index()
    events["symbol"] = symbol
    events["source"] = "Yahoo Finance"
    events["fetched_at"] = datetime.now(timezone.utc).isoformat()

    return events.rename(columns={
        "earnings_date": "earnings_date",
        estimate_col: "expected_eps",
        actual_col: "actual_eps",
    })[EARNINGS_COLUMNS]


def main() -> None:
    print("Retrieving S&P 500 constituents...")

    constituents = get_sp500_constituents()
    print(f"Found {len(constituents)} constituents.")

    today = date.today()
    universe_rows = []
    earnings_rows = []

    for i, constituent in enumerate(constituents, start=1):
        symbol = constituent["symbol"]

        print(f"[{i}/{len(constituents)}] {symbol}", end=" ")

        try:
            events = get_earnings(symbol)

            if not events.empty:
                earnings_rows.extend(events.to_dict("records"))

                # Upcoming announcement.
                upcoming = events[
                    events["earnings_date"] >= today
                ].sort_values("earnings_date")

                # Most recent announcement with actual EPS available.
                historical = events[
                    (events["earnings_date"] < today)
                    & events["actual_eps"].notna()
                ].sort_values("earnings_date", ascending=False)

                next_event = (
                    upcoming.iloc[0] if not upcoming.empty else None
                )

                last_event = (
                    historical.iloc[0] if not historical.empty else None
                )

                universe_rows.append({
                    **constituent,
                    "next_earnings_date": (
                        next_event["earnings_date"]
                        if next_event is not None else ""
                    ),
                    "expected_eps": (
                        next_event["expected_eps"]
                        if next_event is not None else float("nan")
                    ),
                    "last_reported_date": (
                        last_event["earnings_date"]
                        if last_event is not None else ""
                    ),
                    "actual_eps": (
                        last_event["actual_eps"]
                        if last_event is not None else float("nan")
                    ),
                    "earnings_data_status": "available",
                })

                print(f"| {len(events)} events")

            else:
                universe_rows.append({
                    **constituent,
                    "next_earnings_date": "",
                    "expected_eps": float("nan"),
                    "last_reported_date": "",
                    "actual_eps": float("nan"),
                    "earnings_data_status": "no_data",
                })

                print("| no earnings data")

        except Exception as exc:
            universe_rows.append({
                **constituent,
                "next_earnings_date": "",
                "expected_eps": float("nan"),
                "last_reported_date": "",
                "actual_eps": float("nan"),
                "earnings_data_status": f"error: {str(exc)[:100]}",
            })

            print(f"| ERROR: {exc}")

        # Avoid hammering Yahoo Finance with hundreds of requests.
        time.sleep(0.15)

    universe = pd.DataFrame(universe_rows, columns=UNIVERSE_COLUMNS)
    earnings = pd.DataFrame(earnings_rows, columns=EARNINGS_COLUMNS)

    universe.to_csv("universe.csv", index=False)
    earnings.to_csv("earnings_history.csv", index=False)

    successful = (
        universe["earnings_data_status"] == "available"
    ).sum()

    print("\nFinished.")
    print(f"Universe: {len(universe)} symbols")
    print(f"Earnings data available: {successful}")
    print(f"Earnings events collected: {len(earnings)}")
    print("Created universe.csv")
    print("Created earnings_history.csv")


if __name__ == "__main__":
    main()
