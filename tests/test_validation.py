import unittest

import duckdb

from src.validation import validate_business_rules, validate_temporal_consistency


class ValidationTests(unittest.TestCase):
    def setUp(self):
        self.connection = duckdb.connect()
        for table in ("raw_sales", "eval_sales"):
            self.connection.execute(
                f"""
                CREATE TABLE {table} (
                    sale_amount DOUBLE,
                    discount DOUBLE,
                    activity_flag INTEGER,
                    holiday_flag INTEGER,
                    stock_hour6_22_cnt INTEGER,
                    dt VARCHAR,
                    precpt DOUBLE,
                    avg_wind_level DOUBLE,
                    avg_temperature DOUBLE,
                    avg_humidity DOUBLE
                )
                """
            )
        self.connection.execute(
            """
            INSERT INTO raw_sales VALUES
                (1.0, 0.9, 0, 0, 2, '2025-01-01', 0.0, 1.0, 20.0, 50.0)
            """
        )
        self.connection.execute(
            """
            INSERT INTO eval_sales VALUES
                (1.2, 1.0, 0, 0, 0, '2025-01-02', 0.0, 1.1, 21.0, 52.0)
            """
        )

    def tearDown(self):
        self.connection.close()

    def test_business_rules_accept_valid_fixture(self):
        validate_business_rules(self.connection)

    def test_business_rules_reject_negative_normalized_sales(self):
        self.connection.execute(
            "UPDATE raw_sales SET sale_amount = -1.0"
        )
        with self.assertRaisesRegex(ValueError, "invalid_sales"):
            validate_business_rules(self.connection)

    def test_training_and_evaluation_dates_must_not_overlap(self):
        validate_temporal_consistency(self.connection)
        self.connection.execute(
            "UPDATE eval_sales SET dt = '2025-01-01'"
        )
        with self.assertRaisesRegex(ValueError, "Temporal overlap"):
            validate_temporal_consistency(self.connection)


if __name__ == "__main__":
    unittest.main()
