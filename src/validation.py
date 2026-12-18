import duckdb

from src.config import EVAL_FILE, TRAIN_FILE


def create_connection():
    con = duckdb.connect()

    con.read_parquet(str(TRAIN_FILE)).create_view("raw_sales")
    con.read_parquet(str(EVAL_FILE)).create_view("eval_sales")

    return con


def validate_row_counts(con):
    for table in ["raw_sales", "eval_sales"]:
        count = con.execute(
            f"SELECT COUNT(*) FROM {table}"
        ).fetchone()[0]

        if count == 0:
            raise ValueError(f"{table} is empty")

        print(f"{table}: {count:,} records")


def validate_schema(con):
    expected_schema = {
        "city_id": "BIGINT",
        "store_id": "BIGINT",
        "management_group_id": "BIGINT",
        "first_category_id": "BIGINT",
        "second_category_id": "BIGINT",
        "third_category_id": "BIGINT",
        "product_id": "BIGINT",
        "dt": "VARCHAR",
        "sale_amount": "DOUBLE",
        "hours_sale": "DOUBLE[]",
        "stock_hour6_22_cnt": "INTEGER",
        "hours_stock_status": "INTEGER[]",
        "activity_flag": "INTEGER",
        "discount": "DOUBLE",
        "holiday_flag": "INTEGER",
        "precpt": "DOUBLE",
        "avg_temperature": "DOUBLE",
        "avg_humidity": "DOUBLE",
        "avg_wind_level": "DOUBLE"
    }

    for table in ["raw_sales", "eval_sales"]:
        columns = con.execute(
            f"DESCRIBE {table}"
        ).fetchall()

        actual_schema = {
            row[0]: row[1] for row in columns
        }

        if actual_schema != expected_schema:
            raise ValueError(f"{table}: Schema mismatch")

        print(f"{table}: Schema validation passed")


def validate_nulls(con):
    for table in ["raw_sales", "eval_sales"]:
        result = con.execute(f"""
            SELECT COUNT(*) - COUNT(COLUMNS(*))
            FROM {table}
        """)

        columns = [col[0] for col in result.description]
        counts = result.fetchone()

        null_columns = {
            column: count
            for column, count in zip(columns, counts)
            if count > 0
        }

        if null_columns:
            raise ValueError(
                f"{table}: Null values detected: {null_columns}"
            )

        print(f"{table}: Null validation passed")


def validate_duplicates(con):
    for table in ["raw_sales", "eval_sales"]:
        duplicate_count = con.execute(f"""
            SELECT
                COUNT(*) -
                COUNT(DISTINCT (store_id, product_id, dt))
            FROM {table}
        """).fetchone()[0]

        if duplicate_count > 0:
            raise ValueError(
                f"{table}: {duplicate_count:,} duplicate records detected"
            )

        print(f"{table}: Duplicate validation passed")


def validate_business_rules(con):
    for table in ["raw_sales", "eval_sales"]:
        result = con.execute(f"""
            SELECT
                COUNT(*) FILTER (
                    WHERE sale_amount < 0
                    OR NOT isfinite(sale_amount)
                ) AS invalid_sales,

                COUNT(*) FILTER (
                    WHERE discount NOT BETWEEN 0 AND 1
                ) AS invalid_discounts,

                COUNT(*) FILTER (
                    WHERE activity_flag NOT IN (0, 1)
                ) AS invalid_activity_flags,

                COUNT(*) FILTER (
                    WHERE holiday_flag NOT IN (0, 1)
                ) AS invalid_holiday_flags,

                COUNT(*) FILTER (
                    WHERE stock_hour6_22_cnt NOT BETWEEN 0 AND 16
                ) AS invalid_stockout_hours,

                COUNT(*) FILTER (
                    WHERE TRY_CAST(dt AS DATE) IS NULL
                ) AS invalid_dates,

                COUNT(*) FILTER (
                    WHERE precpt < 0 OR avg_wind_level < 0
                    OR NOT isfinite(precpt)
                    OR NOT isfinite(avg_wind_level)
                    OR NOT isfinite(avg_temperature)
                    OR NOT isfinite(avg_humidity)
                ) AS invalid_weather

            FROM {table}
        """)

        columns = [col[0] for col in result.description]
        counts = result.fetchone()

        violations = {
            column: count
            for column, count in zip(columns, counts)
            if count > 0
        }

        if violations:
            raise ValueError(
                f"{table}: Business rule violations: {violations}"
            )

        print(f"{table}: Business rule validation passed")

def validate_hourly_arrays(con):
    for table in ["raw_sales", "eval_sales"]:
        result = con.execute(f"""
            SELECT
                COUNT(*) FILTER (
                    WHERE len(hours_sale) != 24
                ) AS invalid_sales_length,

                COUNT(*) FILTER (
                    WHERE len(hours_stock_status) != 24
                ) AS invalid_stock_length,

                COUNT(*) FILTER (
                    WHERE len(list_filter(
                        hours_sale,
                        lambda x: x IS NULL
                            OR x < 0
                            OR NOT isfinite(x)
                    )) > 0
                ) AS invalid_hourly_sales,

                COUNT(*) FILTER (
                    WHERE len(list_filter(
                        hours_stock_status,
                        lambda x: x IS NULL
                            OR x NOT IN (0, 1)
                    )) > 0
                ) AS invalid_hourly_stock

            FROM {table}
        """)

        columns = [col[0] for col in result.description]
        counts = result.fetchone()

        violations = {
            column: count
            for column, count in zip(columns, counts)
            if count > 0
        }

        if violations:
            raise ValueError(
                f"{table}: Hourly array violations: {violations}"
            )

        print(f"{table}: Hourly array validation passed")


def validate_reconciliation(con):
    for table in ["raw_sales", "eval_sales"]:
        result = con.execute(f"""
            SELECT
                COUNT(*) FILTER (
                    WHERE ABS(
                        sale_amount - list_sum(hours_sale)
                    ) > 0.0001
                ) AS inconsistent_sales,

                COUNT(*) FILTER (
                    WHERE stock_hour6_22_cnt !=
                        list_sum(hours_stock_status[7:22])
                ) AS inconsistent_stockout_hours

            FROM {table}
        """)

        columns = [col[0] for col in result.description]
        counts = result.fetchone()

        violations = {
            column: count
            for column, count in zip(columns, counts)
            if count > 0
        }

        if violations:
            raise ValueError(
                f"{table}: Reconciliation failed: {violations}"
            )

        print(f"{table}: Reconciliation passed")


def validate_functional_dependencies(con):
    rules = {
        "store_city": (
            "store_id",
            "city_id"
        ),
        "product_classification": (
            "product_id",
            """(
                management_group_id,
                first_category_id,
                second_category_id,
                third_category_id
            )"""
        ),
        "store_date_weather": (
            "store_id, dt",
            """(
                precpt,
                avg_temperature,
                avg_humidity,
                avg_wind_level
            )"""
        ),
        "date_holiday": (
            "dt",
            "holiday_flag"
        )
    }

    for rule, (keys, attributes) in rules.items():
        violations = con.execute(f"""
            WITH combined AS (
                SELECT * FROM raw_sales
                UNION ALL
                SELECT * FROM eval_sales
            )
            SELECT COUNT(*)
            FROM (
                SELECT {keys}
                FROM combined
                GROUP BY {keys}
                HAVING COUNT(DISTINCT {attributes}) > 1
            ) AS conflicts
        """).fetchone()[0]

        if violations > 0:
            raise ValueError(
                f"{rule}: {violations:,} conflicting groups"
            )

        print(f"{rule}: Dependency validation passed")


def validate_temporal_consistency(con):
    train_end, eval_start = con.execute("""
        SELECT
            (SELECT MAX(CAST(dt AS DATE)) FROM raw_sales),
            (SELECT MIN(CAST(dt AS DATE)) FROM eval_sales)
    """).fetchone()

    if train_end >= eval_start:
        raise ValueError(
            f"Temporal overlap detected: "
            f"Train ends {train_end}, "
            f"evaluation starts {eval_start}"
        )

    print("Temporal consistency validation passed")
    print(f"Training ends: {train_end}")
    print(f"Evaluation starts: {eval_start}")


def validate_all(con):
    print("\nStarting data validation...\n")

    validate_row_counts(con)
    validate_schema(con)
    validate_nulls(con)
    validate_duplicates(con)
    validate_business_rules(con)
    validate_hourly_arrays(con)
    validate_reconciliation(con)
    validate_functional_dependencies(con)
    validate_temporal_consistency(con)

    print("\nAll data validation checks passed.")


if __name__ == "__main__":
    with create_connection() as con:
        validate_all(con)