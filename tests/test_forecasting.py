import unittest

import numpy as np
import pandas as pd

from src.forecasting import (
    FEATURE_COLUMNS,
    build_regressor,
    calculate_metrics,
    engineer_features,
    recursive_forecast,
)


def sample_history(dates, sales):
    rows = []
    for day, sale in zip(dates, sales):
        rows.append(
            {
                "store_id": 1,
                "product_id": 2,
                "city_id": 3,
                "management_group_id": 4,
                "first_category_id": 5,
                "second_category_id": 6,
                "third_category_id": 7,
                "date": day,
                "sale_amount": sale,
                "stockout_hours": 0,
                "discount": 1.0,
                "activity_flag": 0,
                "holiday_flag": False,
                "avg_temperature": 20.0,
                "precipitation": 0.0,
            }
        )
    return pd.DataFrame(rows)


class ForecastFeatureTests(unittest.TestCase):
    def test_calendar_lags_are_exact_and_missing_dates_stay_missing(self):
        dates = pd.to_datetime(["2025-01-01", "2025-01-02", "2025-01-04"])
        features = engineer_features(sample_history(dates, [1.0, 2.0, 4.0]))

        missing_day = features.loc[features.date == pd.Timestamp("2025-01-04")].iloc[0]
        self.assertTrue(np.isnan(missing_day.lag_1))
        self.assertEqual(missing_day.days_since_last_obs, 2)

    def test_training_features_do_not_depend_on_target_or_future_sales(self):
        dates = pd.date_range("2025-01-01", periods=10)
        original = sample_history(dates, list(map(float, range(1, 11))))
        changed = original.copy()
        changed.loc[changed.date >= "2025-01-07", "sale_amount"] = 900.0

        base_features = engineer_features(original)
        changed_features = engineer_features(changed)
        target_date = pd.Timestamp("2025-01-07")
        base_row = base_features.loc[base_features.date == target_date].iloc[0]
        changed_row = changed_features.loc[
            changed_features.date == target_date
        ].iloc[0]
        self.assertEqual(base_row.recent_mean_7obs, changed_row.recent_mean_7obs)
        self.assertEqual(base_row.lag_1, changed_row.lag_1)

    def test_lag_seven_uses_same_calendar_date_not_seventh_available_row(self):
        dates = pd.date_range("2025-01-01", periods=10)
        features = engineer_features(sample_history(dates, list(map(float, range(10)))))
        target = features.loc[features.date == pd.Timestamp("2025-01-10")].iloc[0]
        self.assertEqual(target.lag_7, 2.0)

    def test_calendar_lag_survives_missing_intermediate_dates(self):
        dates = pd.to_datetime(["2025-01-01", "2025-01-04", "2025-01-08"])
        frame = sample_history(dates, [11.0, 4.0, 8.0])
        frame = pd.concat([frame, frame.assign(store_id=2, sale_amount=99.0)])
        result = engineer_features(frame)
        target = result.loc[result.date == pd.Timestamp("2025-01-08")]
        self.assertEqual(target.lag_7.tolist(), [11.0, 99.0])
        self.assertTrue(target.lag_1.isna().all())

    def test_metrics_handle_zero_denominator_explicitly(self):
        result = calculate_metrics([0.0, 0.0], [1.0, 2.0])
        self.assertEqual(result["mae"], 1.5)
        self.assertIsNone(result["wape_pct"])
        self.assertIsNone(result["bias_pct"])

    def test_histogram_gradient_boosting_fits_and_predicts_fixture(self):
        dates = pd.date_range("2025-01-01", periods=100)
        frame = sample_history(dates, np.linspace(0.1, 5.0, len(dates)))
        features = engineer_features(frame)
        model = build_regressor()
        model.fit(
            features[FEATURE_COLUMNS].astype("float32"),
            features.sale_amount.astype("float32"),
        )
        predictions = model.predict(
            features[FEATURE_COLUMNS].tail(5).astype("float32")
        )
        self.assertEqual(len(predictions), 5)
        self.assertTrue(np.isfinite(predictions).all())

    def test_recursive_forecast_returns_each_pair_and_never_uses_future_rows(self):
        history = sample_history(
            pd.date_range("2025-01-01", periods=5),
            [1.0, 2.0, 3.0, 4.0, 5.0],
        )
        history = pd.concat(
            [history, history.assign(store_id=2)], ignore_index=True
        )
        calendar = pd.DataFrame(
            {
                "date": pd.date_range("2025-01-06", periods=2),
                "holiday_flag": [False, False],
            }
        )
        pairs = history[["store_id", "product_id"]].drop_duplicates()

        class FixedModel:
            def __init__(self):
                self.frames = []

            def predict(self, frame):
                self.frames.append(frame.copy())
                return np.full(len(frame), 10.0)

        model = FixedModel()
        predictions, feature_rows = recursive_forecast(
            history, pairs, calendar, model
        )
        self.assertEqual(len(predictions), 4)
        self.assertEqual(set(predictions.horizon), {1, 2})
        self.assertEqual(
            list(feature_rows.columns),
            [
                "store_id",
                "product_id",
                "date",
                *[column for column in FEATURE_COLUMNS if column not in {"store_id", "product_id"}],
            ],
        )
        self.assertEqual(len(feature_rows), 4)
        self.assertEqual(predictions.model_prediction.tolist(), [10.0] * 4)
        self.assertEqual(predictions.naive_prediction.tolist(), [5.0] * 4)
        self.assertEqual(
            predictions.seasonal_naive_prediction.tolist(), [5.0] * 4
        )
        self.assertEqual(
            model.frames[1]["lag_1"].tolist(), [10.0, 10.0]
        )


if __name__ == "__main__":
    unittest.main()
