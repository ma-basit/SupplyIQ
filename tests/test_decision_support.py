import unittest

import pandas as pd

from src.decision_support import build_recommendations


class DecisionSupportTests(unittest.TestCase):
    def test_priority_uses_history_and_forecast_without_claiming_probability(self):
        historical = pd.DataFrame(
            [
                {
                    "store_id": 1,
                    "product_id": 10,
                    "historical_observed_days": 50,
                    "historical_stockout_frequency": 0.6,
                    "historical_avg_daily_sales": 2.0,
                    "recent_observed_days": 20,
                    "recent_availability": 0.65,
                    "last_observed_date": pd.Timestamp("2025-07-13"),
                },
                {
                    "store_id": 2,
                    "product_id": 20,
                    "historical_observed_days": 50,
                    "historical_stockout_frequency": 0.05,
                    "historical_avg_daily_sales": 2.0,
                    "recent_observed_days": 20,
                    "recent_availability": 0.98,
                    "last_observed_date": pd.Timestamp("2025-07-13"),
                },
            ]
        )
        forecasts = pd.DataFrame(
            [
                {
                    "store_id": store,
                    "product_id": product,
                    "date": pd.Timestamp("2025-07-14"),
                    "horizon": 1,
                    "selected_prediction": prediction,
                }
                for store, product, prediction in [(1, 10, 3.0), (2, 20, 2.0)]
            ]
        )

        result = build_recommendations(historical, forecasts)
        high = result.loc[result.store_id == 1].iloc[0]
        low = result.loc[result.store_id == 2].iloc[0]
        self.assertEqual(high.risk_category, "high")
        self.assertEqual(low.risk_category, "low")
        self.assertIn("not calibrated probability", high.risk_score_type)
        self.assertNotIn("purchase order", high.suggested_action.lower())

    def test_missing_risk_for_a_forecast_pair_is_an_explicit_error(self):
        historical = pd.DataFrame(
            columns=[
                "store_id",
                "product_id",
                "historical_observed_days",
                "historical_stockout_frequency",
                "historical_avg_daily_sales",
                "recent_observed_days",
                "recent_availability",
                "last_observed_date",
            ]
        )
        forecasts = pd.DataFrame(
            [
                {
                    "store_id": 9,
                    "product_id": 99,
                    "date": pd.Timestamp("2025-07-14"),
                    "horizon": 1,
                    "selected_prediction": 1.0,
                }
            ]
        )
        with self.assertRaises(ValueError):
            build_recommendations(historical, forecasts)


if __name__ == "__main__":
    unittest.main()
