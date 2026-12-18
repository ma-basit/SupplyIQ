import unittest

import pandas as pd

from src.insights import build_business_report


class BusinessReportTests(unittest.TestCase):
    def test_report_distinguishes_stockout_days_and_unavailable_hours(self):
        metrics = {
            "kpis": {
                "end_date": "2025-07-13",
                "observations": 100,
                "stores": 2,
                "products": 3,
                "store_product_pairs": 4,
                "stockout_day_pct": 50.0,
                "unavailable_hour_pct": 25.0,
                "availability_pct": 75.0,
            },
            "stores": pd.DataFrame(),
            "products": pd.DataFrame(),
            "persistent_pairs": pd.DataFrame(),
            "weekdays": pd.DataFrame(),
            "product_calendar": pd.DataFrame(),
            "monthly": pd.DataFrame(),
            "promotions": pd.DataFrame(),
            "variable_products": pd.DataFrame(),
            "weather": pd.DataFrame(),
            "stockout_duration": pd.DataFrame(),
        }

        report = build_business_report(metrics)
        self.assertIn("50.00%", report)
        self.assertIn("25.00%", report)
        self.assertIn("final evaluation period is excluded", report)
        self.assertIn("not causal estimates", report)


if __name__ == "__main__":
    unittest.main()
