import pandas as pd
import numpy as np

from arsmr.config import MLConfig, Settings
from arsmr.data.earnings_data import EARNINGS_COLUMNS
from arsmr.data.synthetic import SyntheticProvider
from arsmr.features.engineering import (
    EARNINGS_FEATURE_COLS,
    FEATURE_COLS_WITH_EARNINGS,
    add_earnings_features,
)
from arsmr.ml.evaluation import walk_forward_evaluate
from arsmr.ml.training import train_model


def test_current_download_is_not_backfilled():
    idx = pd.MultiIndex.from_tuples(
        [(pd.Timestamp("2024-01-02"), "ABC"),
         (pd.Timestamp("2026-12-08"), "ABC")],
        names=["date", "symbol"],
    )
    features = pd.DataFrame({"ret_1": [0.01, 0.02]}, index=idx)
    earnings = pd.DataFrame([{
        "symbol": "ABC",
        "earnings_date": "2027-01-20",
        "expected_eps": 1.25,
        "actual_eps": np.nan,
        "estimate_available_date": "2026-12-07",
        "actual_available_date": None,
    }])

    result = add_earnings_features(features, earnings)
    assert np.isnan(result.loc[(pd.Timestamp("2024-01-02"), "ABC"),
                               "days_to_earnings"])
    assert result.loc[(pd.Timestamp("2026-12-08"), "ABC"),
                      "days_to_earnings"] == 43


def test_surprise_only_available_after_actual_date():
    idx = pd.MultiIndex.from_tuples(
        [(pd.Timestamp("2026-12-08"), "ABC"),
         (pd.Timestamp("2026-12-10"), "ABC")],
        names=["date", "symbol"],
    )
    features = pd.DataFrame({"ret_1": [0.01, 0.02]}, index=idx)
    earnings = pd.DataFrame([{
        "symbol": "ABC",
        "earnings_date": "2026-12-05",
        "expected_eps": 1.00,
        "actual_eps": 1.20,
        "estimate_available_date": "2026-12-04",
        "actual_available_date": "2026-12-09",
    }])

    result = add_earnings_features(features, earnings)
    assert np.isnan(result.loc[(pd.Timestamp("2026-12-08"), "ABC"),
                               "eps_surprise"])
    assert np.isclose(
        result.loc[(pd.Timestamp("2026-12-10"), "ABC"), "eps_surprise"],
        0.20,
    )


def test_training_passes_earnings_features_to_model():
    fitted_inputs = []

    class CaptureEstimator:
        def fit(self, features, labels):
            fitted_inputs.append(features.copy())
            return self

    earnings = pd.DataFrame([{
        "symbol": "S000",
        "earnings_date": "2026-11-10",
        "expected_eps": 1.25,
        "actual_eps": np.nan,
        "observed_at": "2026-11-26T12:00:00Z",
        "estimate_available_date": "2026-10-30",
        "actual_available_date": None,
        "source": "test",
    }], columns=EARNINGS_COLUMNS)

    train_model(
        SyntheticProvider(n_stocks=12, n_days=320, seed=3),
        [f"S{i:03d}" for i in range(12)],
        Settings(),
        pd.Timestamp("2026-11-27").date(),
        engine_kwargs={
            "clf_factory": CaptureEstimator,
            "reg_factory": CaptureEstimator,
        },
        evaluate=False,
        earnings=earnings,
    )

    assert len(fitted_inputs) == 2
    assert set(EARNINGS_FEATURE_COLS).issubset(fitted_inputs[0].columns)
    assert fitted_inputs[0]["days_to_earnings"].notna().any()


def test_walk_forward_evaluation_accepts_missing_earnings_features():
    class Classifier:
        def fit(self, features, labels):
            return self

        def predict_proba(self, features):
            probabilities = 1 / (1 + np.exp(-features["ret_1"].to_numpy()))
            return np.column_stack((1 - probabilities, probabilities))

    class Regressor:
        def fit(self, features, labels):
            return self

        def predict(self, features):
            return features["ret_1"].to_numpy()

    dates = pd.bdate_range("2020-01-01", periods=260)
    symbols = [f"S{i:02d}" for i in range(30)]
    index = pd.MultiIndex.from_product(
        [dates, symbols], names=["date", "symbol"]
    )
    day = np.repeat(np.arange(len(dates)), len(symbols))
    stock = np.tile(np.arange(len(symbols)), len(dates))
    values = np.sin(day * 0.4 + stock * 0.7)
    features = pd.DataFrame(0.1, index=index, columns=FEATURE_COLS_WITH_EARNINGS)
    features["ret_1"] = values
    features["vol_20d"] = 0.1 + stock * 0.005
    features["close"] = 100 + stock
    features["dollar_vol_20"] = 100_000_000.0
    features[EARNINGS_FEATURE_COLS] = np.nan
    labels = pd.DataFrame(
        {"y_reg": values, "y_clf": (values > 0).astype(float)},
        index=index,
    )

    result, _ = walk_forward_evaluate(
        features,
        labels,
        MLConfig(horizon=2, min_train_days=80, test_days=40),
        engine_kwargs={
            "clf_factory": Classifier,
            "reg_factory": Regressor,
        },
    )

    assert not result.empty
