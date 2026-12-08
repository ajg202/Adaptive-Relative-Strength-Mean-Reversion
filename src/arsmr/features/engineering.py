"""Feature engineering: technical, statistical, and earnings indicators.

RULE: every feature at date t may use only information available by the
decision cutoff for date t. Earnings data must include observation/availability
dates; a current download is never backfilled into earlier historical rows.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from arsmr.config import MomentumConfig
from arsmr.data.market_data import Panels

EARNINGS_FEATURE_COLS = [
    "days_to_earnings",
    "earnings_within_3d",
    "earnings_within_7d",
    "days_since_earnings",
    "eps_surprise",
    "eps_surprise_pct",
    "earnings_calendar_available",
]

# Columns fed to the ML models (order matters for saved models).
# Add earnings features only after retraining models with the updated schema.
# Preserve the existing model schema by default. Opt into the expanded
# schema explicitly after earnings data is supplied and the model is retrained.
FEATURE_COLS = [
    "ret_1", "ret_5", "ret_10", "ret_20", "ret_63", "ret_126",
    "rel_ret_20", "rel_ret_63", "rel_ret_126", "mom_score",
    "dist_sma20", "dist_sma50", "dist_sma200", "rsi14", "vol_20d", "atr14_pct",
    "log_dollar_vol_20", "vol_ratio_5_20", "dd_from_high_126",
    "mom_score_rank", "rel_ret_20_rank", "vol_20d_rank", "rsi14_rank",
]
FEATURE_COLS_WITH_EARNINGS = FEATURE_COLS + EARNINGS_FEATURE_COLS


def _rsi(close: pd.DataFrame, n: int = 14) -> pd.DataFrame:
    d = close.diff()
    up, down = d.clip(lower=0), (-d).clip(lower=0)
    ru = up.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    rd = down.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    return 100 - 100 / (1 + ru / rd)


def _long(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    out = {}
    for name, df in frames.items():
        out[name] = df.unstack()
    long = pd.DataFrame(out)
    long.index = long.index.set_names(["symbol", "date"])
    return long.swaplevel().sort_index()


def add_earnings_features(
    features: pd.DataFrame,
    earnings: pd.DataFrame | None,
) -> pd.DataFrame:
    """Add earnings features to a (date, symbol) MultiIndex feature frame.

    Required earnings columns:
      symbol, earnings_date, expected_eps, actual_eps,
      estimate_available_date, actual_available_date

    Calendar features use the earliest future event that had been observed
    by the feature date. EPS surprise features are exposed only after both
    the estimate and actual EPS are marked available. With the Yahoo provider
    in earnings_data.py, downloaded historical values become available only
    from the fetch date onward, not retrospectively.

    Dates are treated as daily decision dates. If your decision is made at
    the close, availability dates should be conservative (next session when
    the exact release/observation time is unknown).
    """
    if not isinstance(features.index, pd.MultiIndex) or features.index.nlevels != 2:
        raise ValueError("features must have a (date, symbol) MultiIndex")
    if list(features.index.names) != ["date", "symbol"]:
        raise ValueError("features index levels must be named ['date', 'symbol']")

    out = features.copy()
    for col in EARNINGS_FEATURE_COLS:
        out[col] = np.nan

    if earnings is None or earnings.empty:
        return out

    required = {
        "symbol", "earnings_date", "expected_eps", "actual_eps",
        "estimate_available_date", "actual_available_date",
    }
    missing = required - set(earnings.columns)
    if missing:
        raise ValueError(f"earnings data missing columns: {sorted(missing)}")

    ev = earnings.copy()
    ev["symbol"] = ev["symbol"].astype(str)
    for col in ("earnings_date", "estimate_available_date", "actual_available_date"):
        ev[col] = pd.to_datetime(ev[col], errors="coerce").dt.tz_localize(None)
    ev["expected_eps"] = pd.to_numeric(ev["expected_eps"], errors="coerce")
    ev["actual_eps"] = pd.to_numeric(ev["actual_eps"], errors="coerce")
    ev = ev.dropna(subset=["symbol", "earnings_date"])

    # Work per symbol to keep the as-of logic explicit and avoid cross-symbol
    # leakage. The merge_asof step selects the latest calendar observation
    # that was available no later than each decision date.
    result_parts = []
    for symbol, stock_rows in out.groupby(level="symbol", sort=False):
        stock = stock_rows.copy()
        decision_dates = pd.DatetimeIndex(
            pd.to_datetime(stock.index.get_level_values("date")).tz_localize(None)
        )

        stock_events = ev[ev["symbol"] == str(symbol)].copy()
        if stock_events.empty:
            result_parts.append(stock)
            continue

        # Calendar snapshot: for each availability date, record the nearest
        # future announcement known at that point in time.
        snapshots = []
        for available_date, group in stock_events.dropna(
            subset=["estimate_available_date"]
        ).groupby("estimate_available_date"):
            future = group[group["earnings_date"] > available_date]
            if future.empty:
                continue
            next_event = future.sort_values("earnings_date").iloc[0]
            snapshots.append({
                "available_date": available_date,
                "next_earnings_date": next_event["earnings_date"],
            })

        if snapshots:
            snap = pd.DataFrame(snapshots).sort_values("available_date")
            left = pd.DataFrame({"decision_date": decision_dates})
            left["_row_order"] = np.arange(len(left))
            merged = pd.merge_asof(
                left.sort_values("decision_date"),
                snap.sort_values("available_date"),
                left_on="decision_date",
                right_on="available_date",
                direction="backward",
            ).sort_values("_row_order")

            next_dates = pd.to_datetime(merged["next_earnings_date"])
            days = (next_dates - decision_dates).dt.days.astype(float)
            valid = next_dates.notna() & (days >= 0)
            stock["days_to_earnings"] = np.where(valid, days, np.nan)
            stock["earnings_within_3d"] = np.where(
                valid, (days <= 3).astype(float), np.nan
            )
            stock["earnings_within_7d"] = np.where(
                valid, (days <= 7).astype(float), np.nan
            )
            stock["earnings_calendar_available"] = (
                merged["available_date"].notna().astype(float).to_numpy()
            )
        else:
            stock["earnings_calendar_available"] = 0.0

        # Historical surprise is available only after BOTH inputs are
        # available. A current vendor download therefore cannot leak its
        # historical actuals into prior years.
        actual_events = stock_events.dropna(
            subset=["actual_available_date", "estimate_available_date",
                    "expected_eps", "actual_eps"]
        ).copy()
        actual_events = actual_events[
            actual_events["actual_available_date"]
            >= actual_events["estimate_available_date"]
        ]
        if not actual_events.empty:
            actual_events["eps_surprise"] = (
                actual_events["actual_eps"] - actual_events["expected_eps"]
            )
            denom = actual_events["expected_eps"].abs().replace(0, np.nan)
            actual_events["eps_surprise_pct"] = (
                actual_events["eps_surprise"] / denom
            )

            # For each decision date, use the latest surprise whose actual
            # result was available by that date.
            surprises = (
                actual_events.sort_values("actual_available_date")
                .drop_duplicates("actual_available_date", keep="last")
            )
            left = pd.DataFrame({"decision_date": decision_dates})
            left["_row_order"] = np.arange(len(left))
            merged_s = pd.merge_asof(
                left.sort_values("decision_date"),
                surprises[[
                    "actual_available_date", "eps_surprise", "eps_surprise_pct"
                ]].sort_values("actual_available_date"),
                left_on="decision_date",
                right_on="actual_available_date",
                direction="backward",
            ).sort_values("_row_order")
            stock["eps_surprise"] = merged_s["eps_surprise"].to_numpy()
            stock["eps_surprise_pct"] = merged_s["eps_surprise_pct"].to_numpy()

        # Calendar distance since the latest announcement. Actual availability
        # date is used instead of assuming the event date's release time.
        reported = stock_events.dropna(subset=["actual_available_date"])
        if not reported.empty:
            reported_dates = np.sort(
                reported["actual_available_date"].dropna().unique()
            )
            positions = np.searchsorted(
                reported_dates, decision_dates.to_numpy(), side="right"
            ) - 1
            since = np.full(len(decision_dates), np.nan)
            valid_pos = positions >= 0
            since[valid_pos] = (
                decision_dates.to_numpy()[valid_pos]
                - reported_dates[positions[valid_pos]]
            ) / np.timedelta64(1, "D")
            stock["days_since_earnings"] = since

        result_parts.append(stock)

    result = pd.concat(result_parts).sort_index()
    return result


def build_features(
    p: Panels,
    benchmark: str,
    mom: MomentumConfig | None = None,
    earnings: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Return long DataFrame indexed (date, symbol); benchmark excluded."""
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
    f["mom_score"] = (
        mom.w20 * f["rel_ret_20"]
        + mom.w63 * f["rel_ret_63"]
        + mom.w126 * f["rel_ret_126"]
    )

    for n in (20, 50, 200):
        f[f"dist_sma{n}"] = close / close.rolling(n).mean() - 1
    f["rsi14"] = _rsi(close)
    daily = close.pct_change()
    f["vol_20d"] = daily.rolling(20).std() * np.sqrt(252)
    prev = close.shift(1)
    tr = np.maximum(
        np.maximum(high - low, (high - prev).abs()),
        (low - prev).abs(),
    )
    f["atr14_pct"] = (
        tr.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean() / close
    )
    dollar_vol = (close * vol).rolling(20).mean()
    f["dollar_vol_20"] = dollar_vol
    f["log_dollar_vol_20"] = np.log1p(dollar_vol)
    f["vol_ratio_5_20"] = vol.rolling(5).mean() / vol.rolling(20).mean()
    f["dd_from_high_126"] = close / close.rolling(126).max() - 1
    f["close"] = close

    long = _long(f)

    for src in ("mom_score", "rel_ret_20", "vol_20d", "rsi14"):
        long[f"{src}_rank"] = long.groupby(level="date")[src].rank(pct=True)

    breadth = (
        (close > close.rolling(50).mean())
        .where(close.rolling(50).mean().notna())
        .mean(axis=1)
    )
    mkt = pd.DataFrame({
        "mkt_ret_20": bench.pct_change(20),
        "mkt_vol_20": bench.pct_change().rolling(20).std() * np.sqrt(252),
        "mkt_breadth_50": breadth,
        "mkt_dist_sma200": bench / bench.rolling(200).mean() - 1,
    })
    dates = long.index.get_level_values("date")
    for col in mkt.columns:
        long[col] = mkt[col].reindex(dates).to_numpy()

    return add_earnings_features(long, earnings)

def market_context(p: Panels, benchmark: str) -> tuple[pd.Series, pd.Series]:
    """(benchmark close, breadth_50) used by the regime detector."""
    close = p.close
    stocks = [c for c in close.columns if c != benchmark]
    ma = close[stocks].rolling(50).mean()
    breadth = (close[stocks] > ma).where(ma.notna()).mean(axis=1)
    return close[benchmark], breadth
