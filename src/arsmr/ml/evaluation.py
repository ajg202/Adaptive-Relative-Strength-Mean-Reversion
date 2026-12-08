"""Walk-forward evaluation: the first gate any model must pass.

All numbers are strictly out-of-sample (purged walk-forward). Alongside the model we score
NAIVE baselines so we can tell skill from exposure:

  momentum      rank by the momentum score
  highest_vol   rank by 20d volatility  <- a "no-skill" basket of the riskiest stocks

Reported (non-overlapping `horizon`-day periods, net of costs, excess vs SPY):
  * top-10 / top-decile baskets, long-short decile spread, per-year breakdown, paired tests
  * IC with a t-stat computed on NON-overlapping dates (overlapping labels would inflate it)
  * VOL-NEUTRAL versions: the label has its same-day volatility-quintile mean removed, so a score
    must beat "just prefer risky stocks" to look good
  * how correlated each score is with volatility, and the model's top features (last fold)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from arsmr.config import MLConfig, Settings
from arsmr.features.engineering import FEATURE_COLS_WITH_EARNINGS, EARNINGS_FEATURE_COLS
from arsmr.ml.cv import walk_forward_splits
from arsmr.ml.engine import MLEngine

# columns the strategy rule filters need that are not model inputs
RULE_EXTRA = ["close", "dollar_vol_20"]
SCORES = {"model": "score", "momentum": "mom_score", "highest_vol": "vol_20d"}


def _ic_series(df: pd.DataFrame, score_col: str, label: str = "y_reg") -> pd.Series:
    def one(g: pd.DataFrame) -> float:
        if g[score_col].nunique() < 3:
            return np.nan
        return g[score_col].rank().corr(g[label].rank())
    return df.groupby(level="date").apply(one)


def _ic_summ(s: pd.Series, step: int) -> dict:
    """Mean IC plus a t-stat that does not depend on an arbitrary starting date: with `step`-day labels,
    consecutive dates overlap, so we take every step-th date (non-overlapping) for each of the `step`
    possible offsets and average the resulting t-stats."""
    s = s.dropna()
    ts = []
    for off in range(step):
        no = s.iloc[off::step]
        sd = no.std(ddof=1)
        if len(no) > 2 and sd > 0:
            ts.append(no.mean() / (sd / np.sqrt(len(no))))
    return {"mean_ic": float(s.mean()), "n_nonoverlap": int(len(s) // step),
            "t_stat_nonoverlap": float(np.mean(ts)) if ts else None}


def _buckets(df: pd.DataFrame, score_col: str, step: int, k: int | None = None,
             frac: float | None = None, label: str = "y_reg") -> pd.DataFrame:
    dates = sorted(df.index.get_level_values("date").unique())[::step]
    rows = {}
    for d in dates:
        g = df.xs(d, level="date")
        kk = k if k is not None else max(1, int(len(g) * frac))
        if len(g) < kk * 2:
            continue
        rows[d] = {"long": g.nlargest(kk, score_col)[label].mean(),
                   "short": g.nsmallest(kk, score_col)[label].mean()}
    return pd.DataFrame.from_dict(rows, orient="index", columns=["long", "short"])


def _summ(r: pd.Series, step: int, mean_key: str = "mean_excess_per_period") -> dict:
    r = r.dropna()
    n = len(r)
    if n < 3:
        return {"n_periods": n}
    sd = r.std(ddof=1)
    return {"n_periods": n, mean_key: float(r.mean()), "hit_rate": float((r > 0).mean()),
            "ann_sharpe_of_excess": float(r.mean() / sd * np.sqrt(252 / step)) if sd > 0 else None,
            "t_stat": float(r.mean() / (sd / np.sqrt(n))) if sd > 0 else None}


def _vol_neutral_label(res: pd.DataFrame, n_buckets: int = 5) -> pd.Series:
    """Percentile rank (centred at 0) of excess return WITHIN the stock's same-day volatility quintile.
    Rank-based on purpose: subtracting bucket MEANS from skewed returns is inconsistent with a rank IC."""
    bucket = res.groupby(level="date")["vol_20d"].transform(
        lambda s: pd.qcut(s, n_buckets, labels=False, duplicates="drop"))
    return res.groupby([pd.Grouper(level="date"), bucket])["y_reg"].rank(pct=True) - 0.5


def _rule_tests(res: pd.DataFrame, step: int, st: Settings, pick_n: int = 5, min_cand: int = 6) -> dict:
    """Tests the strategies EXACTLY as configured (no tuning), plus the real architecture
    'rules filter -> ML ranks inside the pool -> take the top few'. Fixed `horizon`-day holds, entry next open,
    net of costs. Excludes stops, trend-break exits and regime gating, so it measures ENTRY QUALITY only."""
    from arsmr.strategy.mean_reversion import mean_reversion_candidates
    from arsmr.strategy.momentum import momentum_candidates

    pools = {
        "momentum": lambda f: momentum_candidates(f, st.universe, st.momentum),
        "mean_reversion": lambda f: mean_reversion_candidates(f, st.universe, st.mean_reversion),
    }
    dates = sorted(res.index.get_level_values("date").unique())[::step]
    out = {}
    for name, fn in pools.items():
        rows = {}
        for d in dates:
            f = res.xs(d, level="date")
            c = fn(f)
            if len(c) < min_cand:
                continue
            rows[d] = {"pool": c["y_reg"].mean(), "ml_pick": c.nlargest(pick_n, "score")["y_reg"].mean(),
                       "universe": f["y_reg"].mean(), "n": len(c)}
        t = pd.DataFrame.from_dict(rows, orient="index")
        if t.empty:
            out[name] = {"n_periods": 0}
            continue
        out[name] = {
            "periods_with_enough_candidates": int(len(t)), "of_total_periods": len(dates),
            "avg_candidates": float(t["n"].mean()),
            "pool_minus_universe": _summ(t["pool"] - t["universe"], step),
            "ml_top5_minus_universe": _summ(t["ml_pick"] - t["universe"], step),
            "ml_top5_minus_whole_pool": _summ(t["ml_pick"] - t["pool"], step),
        }
    return out


def _top_features(eng: MLEngine, n: int = 8) -> dict:
    out = {}
    for name, m in (("classifier", eng.clf), ("regressor", eng.reg)):
        imp = getattr(m, "feature_importances_", None)
        if imp is not None:
            s = pd.Series(imp, index=eng.feature_cols).sort_values(ascending=False).head(n)
            out[name] = {k: round(float(v), 4) for k, v in s.items()}
    return out


def walk_forward_evaluate(X: pd.DataFrame, labels: pd.DataFrame, cfg: MLConfig,
                          engine_kwargs: dict | None = None, top_k: int = 10,
                          settings: Settings | None = None, max_train_days: int | None = None
                          ) -> tuple[pd.DataFrame, dict]:

    engine_kwargs = engine_kwargs or {}
    settings = settings or Settings()

    feature_cols = engine_kwargs.get("feature_cols") or FEATURE_COLS_WITH_EARNINGS

    # Preserve the complete dataset initially.
    cols = feature_cols + [c for c in RULE_EXTRA if c not in feature_cols]
    data = X[cols].join(labels).dropna(subset=["y_clf", "y_reg"])

    # Remove infinite values from required model features.
    data[feature_cols] = data[feature_cols].replace(
        [np.inf, -np.inf], np.nan
    )


    # Separate technical features from earnings features.
    technical_cols = [
        c for c in feature_cols
        if c not in EARNINGS_FEATURE_COLS
    ]

    earnings_cols = [
        c for c in feature_cols
        if c in EARNINGS_FEATURE_COLS
    ]

    # Technical features must be available.
    data[technical_cols] = data[technical_cols].replace(
        [np.inf, -np.inf], np.nan
    )

    valid_features = data[technical_cols].notna().all(axis=1)

    # Earnings information may be unavailable.
    # Use neutral values for missing observations, with availability
    # indicators retained to distinguish missing from actual zero.
    for col in earnings_cols:
        data[col] = data[col].replace([np.inf, -np.inf], np.nan).fillna(0)

    data = data.loc[valid_features].copy()

    print("\n--- Feature Eligibility ---")
    print("Rows retained:", len(data))
    print("Rows excluded:", int((~valid_features).sum()))
    print("Unique dates:", data.index.get_level_values("date").nunique())
    print("Unique symbols:", data.index.get_level_values("symbol").nunique())


    # Keep only observations with valid model features.
    print("\n--- Missing Feature Analysis ---")

    missing = (
        data[feature_cols]
        .isna()
        .mean()
        .sort_values(ascending=False)
    )

    print("Feature missing percentages:")
    print((missing * 100).round(2).to_string())

    print("\nFeatures with 100% missing values:")
    print(missing[missing == 1.0].index.tolist())
    valid_features = data[feature_cols].notna().all(axis=1)
    data = data.loc[valid_features]

    # Report how much data was excluded.
    print("\n--- Walk-Forward Data Diagnostics ---")
    print("Rows before feature filtering:", len(valid_features))
    print("Rows after feature filtering:", len(data))
    print("Rows excluded:", int((~valid_features).sum()))
    print("Unique dates remaining:",
        data.index.get_level_values("date").nunique())
    print("Unique symbols remaining:",
        data.index.get_level_values("symbol").nunique())

    dates = data.index.get_level_values("date")

    gap = cfg.horizon + 2
    oos, last_eng = [], None
    unique_dates = pd.Index(dates.unique()).sort_values()

    print("\n--- Fold Configuration ---")
    print("Unique dates:", len(unique_dates))
    print("Minimum training days:", cfg.min_train_days)
    print("Test days:", cfg.test_days)
    print("Gap:", gap)
    print("Maximum training days:", max_train_days)
    for tr_d, te_d in walk_forward_splits(dates.unique(), cfg.min_train_days, cfg.test_days, gap,
                                           max_train=max_train_days):
        tr, te = data[dates.isin(tr_d)], data[dates.isin(te_d)]
        last_eng = MLEngine(**engine_kwargs).fit(tr, tr["y_clf"], tr["y_reg"])
        oos.append(te.join(last_eng.predict(te)))
    if not oos:
        raise ValueError("Not enough history for walk-forward evaluation")
    res = pd.concat(oos)
    res["y_neutral"] = _vol_neutral_label(res)
    step = cfg.horizon

    top = {n: _buckets(res, c, step, k=top_k) for n, c in SCORES.items()}
    dec = {n: _buckets(res, c, step, frac=0.10) for n, c in SCORES.items()}
    dec_n = {n: _buckets(res, c, step, frac=0.10, label="y_neutral") for n, c in SCORES.items()}
    ics = {n: _ic_series(res, c) for n, c in SCORES.items()}
    ics_n = {n: _ic_series(res, c, "y_neutral") for n, c in SCORES.items()}

    print("\n--- AUC Diagnostics ---")
    print("Total evaluation rows:", len(res))
    print("Missing labels:", res["y_clf"].isna().sum())
    print("Missing predictions:", res["p_outperform"].isna().sum())
    print(
        "Infinite predictions:",
        np.isinf(res["p_outperform"].dropna()).sum()
    )

    print("\nPrediction distribution:")
    print(res["p_outperform"].describe())

    print("\nRows with invalid predictions:")
    print(
        res.loc[
            ~np.isfinite(res["p_outperform"]),
            ["y_clf", "p_outperform"]
        ].head(10)
    )

    diag = {
        "ic": {n: _ic_summ(s, step) for n, s in ics.items()},
        "top10": {n: _summ(t["long"], step) for n, t in top.items()},
        "top_decile": {n: _summ(t["long"], step) for n, t in dec.items()},
        "long_short_decile": {n: _summ(t["long"] - t["short"], step) for n, t in dec.items()},
        "paired_top10_model_minus_momentum": _summ(top["model"]["long"] - top["momentum"]["long"], step),
        "paired_top10_model_minus_highest_vol": _summ(top["model"]["long"] - top["highest_vol"]["long"], step),
        "by_year_top10_mean_excess": {
            n: {int(y): round(float(v), 5) for y, v in t["long"].groupby(t.index.year).mean().items()}
            for n, t in top.items()},
        # ---- is it just a volatility bet? ----
        "vol_neutral": {
            "ic": {n: _ic_summ(s, step) for n, s in ics_n.items()},
            "label": "percentile rank of excess return within same-day vol quintile (centred at 0)",
            "long_short_decile_rank_spread": {
                n: _summ(t["long"] - t["short"], step, "mean_rank_spread") for n, t in dec_n.items()},
        },
        "score_vs_vol_rank_corr": {
            n: float(_ic_series(res.assign(_v=res["vol_20d"]), c, "_v").mean()) for n, c in SCORES.items()},
        "top_features_last_fold": _top_features(last_eng),
        "strategy_rules_as_configured": _rule_tests(res, step, settings),
    }

    valid_auc = (
        res["y_clf"].notna()
        & res["p_outperform"].notna()
        & np.isfinite(res["p_outperform"])
    )

    auc_data = res.loc[valid_auc]

    auc = (
        float(roc_auc_score(
            auc_data["y_clf"],
            auc_data["p_outperform"]
        ))
        if auc_data["y_clf"].nunique() == 2
        else float("nan")
    )

    metrics = {
        "oos_rows": len(res),
        "oos_first_date": str(res.index.get_level_values("date").min().date()),
        "oos_last_date": str(res.index.get_level_values("date").max().date()),
        "auc": auc,
        "prediction_coverage": float(valid_auc.mean()),
        "missing_predictions": int((~valid_auc).sum()),
        "ic_model": diag["ic"]["model"]["mean_ic"], "ic_momentum_baseline": diag["ic"]["momentum"]["mean_ic"],
        "topk_model": diag["top10"]["model"], "topk_momentum_baseline": diag["top10"]["momentum"],
        "universe_mean_excess": float(res["y_reg"].mean()),
        "diagnostics": diag,
    }
    return res, metrics