"""ML engine: two specialised gradient-boosted models.

    Model A (classifier): P(stock beats SPY over h days, after costs)
    Model B (regressor) : E[excess return over h days, after costs]

Ranking score = average of the two cross-sectional percentile ranks, so a stock
needs both a good hit-probability AND a good expected magnitude to rank high.
XGBoost is the default backend; factories are injectable so tests/offline runs
can substitute any scikit-learn-compatible estimator that accepts NaN inputs.

Missing features are left as NaN and handled natively by the trees.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import joblib
import numpy as np
import pandas as pd

from arsmr.features.engineering import FEATURE_COLS_WITH_EARNINGS

def default_classifier():
    from xgboost import XGBClassifier
    return XGBClassifier(n_estimators=2000, max_depth=3, learning_rate=0.02, subsample=0.7,
                         colsample_bytree=0.7, min_child_weight=20, reg_lambda=10.0,
                         tree_method="hist", eval_metric="logloss", n_jobs=-1, random_state=42)


def default_regressor():
    from xgboost import XGBRegressor
    return XGBRegressor(n_estimators=2000, max_depth=3, learning_rate=0.02, subsample=0.7,
                         colsample_bytree=0.7, min_child_weight=20, reg_lambda=10.0,
                         tree_method="hist", eval_metric="logloss", n_jobs=-1, random_state=42)


def sklearn_factories():
    """Offline/dev substitute when xgboost isn't installed. Same interface, different trees."""
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    kw = dict(max_depth=3, learning_rate=0.05, max_iter=150, min_samples_leaf=100, l2_regularization=5.0, random_state=42)
    return (lambda: HistGradientBoostingClassifier(**kw)), (lambda: HistGradientBoostingRegressor(**kw))


class MLEngine:
    def __init__(self, clf_factory: Callable = default_classifier,
                 reg_factory: Callable = default_regressor,
                 feature_cols: list[str] | None = None, winsor: float = 0.01,
                 required_cols: list[str] | None = None):
        self.clf_factory, self.reg_factory = clf_factory, reg_factory
        self.feature_cols = feature_cols or FEATURE_COLS_WITH_EARNINGS
        self.required_cols = list(required_cols or [])   # features that must be present
        unknown = set(self.required_cols) - set(self.feature_cols)
        if unknown:
            raise ValueError(f"required_cols not in feature_cols: {sorted(unknown)}")
        self.winsor = winsor
        self.clf = self.reg = None
        self.trained_through: pd.Timestamp | None = None

    # -- shared preprocessing ---------------------------------------------------
    def _prepare(self, X: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
        """Return numeric features and a mask of rows that are usable."""
        Xf = (X[self.feature_cols]
              .apply(pd.to_numeric, errors="coerce")
              .astype(float)                      # turns pd.NA into np.nan
              .replace([np.inf, -np.inf], np.nan))
        # Skip only rows with no information at all, or lacking a required feature
        ok = Xf.notna().any(axis=1) & Xf[self.required_cols].notna().all(axis=1)
        bad = Xf.loc[~ok]

        if not bad.empty:
            print("\n--- Rejected Prediction Features ---")
            print("Rejected rows:", len(bad))

            for idx, row in bad.iterrows():
                missing = row.index[row.isna()].tolist()
                print(idx, "Missing:", missing)
        return Xf, ok

    # -- training -------------------------------------------------------------
    def fit(self, X: pd.DataFrame, y_clf: pd.Series, y_reg: pd.Series) -> "MLEngine":
        Xf, ok = self._prepare(X)
        df = Xf[ok].join(y_clf.rename("c")).join(y_reg.rename("r"))
        df = df.dropna(subset=["c", "r"])         # only the TARGETS must exist
        X_train = df[self.feature_cols]
        lo, hi = df["r"].quantile([self.winsor, 1 - self.winsor])   # tame outliers in the target
        self.clf = self.clf_factory().fit(X_train, df["c"].astype(int))
        self.reg = self.reg_factory().fit(X_train, df["r"].clip(lo, hi))
        self.trained_through = df.index.get_level_values("date").max()
        return self

    # -- inference ------------------------------------------------------------
    def predict(self, X: pd.DataFrame) -> pd.DataFrame:
        if self.clf is None:
            raise RuntimeError("Model not trained")
        Xf, ok = self._prepare(X)
        out = pd.DataFrame(index=Xf.index, columns=["p_outperform", "exp_excess", "score"], dtype=float)
        if ok.any():
            Xo = Xf[ok]
            out.loc[ok, "p_outperform"] = self.clf.predict_proba(Xo)[:, 1]
            out.loc[ok, "exp_excess"] = self.reg.predict(Xo)
            g = out.groupby(level="date")
            out["score"] = 0.5 * g["p_outperform"].rank(pct=True) + 0.5 * g["exp_excess"].rank(pct=True)
        return out

    # -- persistence ----------------------------------------------------------
    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"clf": self.clf, "reg": self.reg, "cols": self.feature_cols,
                     "required": self.required_cols, "through": self.trained_through}, path)

    @classmethod
    def load(cls, path: str | Path) -> "MLEngine":
        d = joblib.load(path)
        e = cls(feature_cols=d["cols"], required_cols=d.get("required"))
        e.clf, e.reg, e.trained_through = d["clf"], d["reg"], d["through"]
        return e