
from src.config import PROCESSED_DIR
from src.validation import create_connection

TABLES = (
    "dim_store",
    "dim_product",
    "dim_date",
    "fact_daily_sales",
    "fact_daily_weather",
)


def create_combined_view(con):
    con.execute("""
        CREATE OR REPLACE VIEW combined_sales AS
        SELECT * FROM raw_sales
        UNION ALL BY NAME
        SELECT * FROM eval_sales
    """)

    print("Combined source view created")


# =========================
# Dimension transformations
# =========================

def transform_dim_store(con):
    con.execute("""
        CREATE OR REPLACE TABLE dim_store AS
        SELECT DISTINCT
            CAST(store_id AS INTEGER) AS store_id,
            CAST(city_id AS INTEGER) AS city_id
        FROM combined_sales
    """)

    print("Store dimension transformed")


def transform_dim_product(con):
    con.execute("""
        CREATE OR REPLACE TABLE dim_product AS
        SELECT DISTINCT
            CAST(product_id AS INTEGER) AS product_id,
            CAST(management_group_id AS INTEGER) AS management_group_id,
            CAST(first_category_id AS INTEGER) AS first_category_id,
            CAST(second_category_id AS INTEGER) AS second_category_id,
            CAST(third_category_id AS INTEGER) AS third_category_id
        FROM combined_sales
    """)

    print("Product dimension transformed")


def transform_dim_date(con):
    con.execute("""
        CREATE OR REPLACE TABLE dim_date AS
        SELECT DISTINCT
            CAST(dt AS DATE) AS date,
            CAST(YEAR(CAST(dt AS DATE)) AS SMALLINT) AS year,
            CAST(MONTH(CAST(dt AS DATE)) AS SMALLINT) AS month,
            CAST(QUARTER(CAST(dt AS DATE)) AS SMALLINT) AS quarter,
            CAST(ISODOW(CAST(dt AS DATE)) AS SMALLINT) AS weekday,
            CAST(holiday_flag AS BOOLEAN) AS holiday_flag
        FROM combined_sales
    """)

    print("Date dimension transformed")


# ====================
# Fact transformations
# ====================

def transform_fact_daily_sales(con):
    con.execute("""
        CREATE OR REPLACE TABLE fact_daily_sales AS
        SELECT
            CAST(store_id AS INTEGER) AS store_id,
            CAST(product_id AS INTEGER) AS product_id,
            CAST(dt AS DATE) AS date,
            sale_amount,
            CAST(stock_hour6_22_cnt AS SMALLINT) AS stockout_hours,
            discount,
            CAST(activity_flag AS BOOLEAN) AS activity_flag
        FROM combined_sales
    """)

    print("Daily sales fact table transformed")


def transform_fact_daily_weather(con):
    con.execute("""
        CREATE OR REPLACE TABLE fact_daily_weather AS
        SELECT DISTINCT
            CAST(store_id AS INTEGER) AS store_id,
            CAST(dt AS DATE) AS date,
            precpt AS precipitation,
            avg_temperature,
            avg_humidity,
            avg_wind_level
        FROM combined_sales
    """)

    print("Daily weather fact table transformed")


# ==============================
# Post-transformation validation
# ==============================

def verify_dimensions(con):
    dimensions = {
        "dim_store": "store_id",
        "dim_product": "product_id",
        "dim_date": "date"
    }

    for table, key in dimensions.items():
        total, unique = con.execute(f"""
            SELECT
                COUNT(*),
                COUNT(DISTINCT {key})
            FROM {table}
        """).fetchone()

        if total == 0 or total != unique:
            raise ValueError(
                f"{table}: Dimension verification failed"
            )

        print(f"{table}: {total:,} unique records")


def verify_facts(con):
    rules = {
        "fact_daily_sales": (
            "store_id, product_id, date",
            "SELECT COUNT(*) FROM combined_sales"
        ),
        "fact_daily_weather": (
            "store_id, date",
            """
            SELECT COUNT(DISTINCT (store_id, dt))
            FROM combined_sales
            """
        )
    }

    for table, (keys, source_query) in rules.items():
        expected = con.execute(source_query).fetchone()[0]

        total, unique = con.execute(f"""
            SELECT
                COUNT(*),
                COUNT(DISTINCT ({keys}))
            FROM {table}
        """).fetchone()

        if total != expected or total != unique:
            raise ValueError(
                f"{table}: Verification failed. "
                f"Expected={expected}, Total={total}, Unique={unique}"
            )

        print(f"{table}: {total:,} records verified")


def verify_referential_integrity(con):
    relationships = [
        ("fact_daily_sales", "dim_store", "store_id"),
        ("fact_daily_sales", "dim_product", "product_id"),
        ("fact_daily_sales", "dim_date", "date"),
        ("fact_daily_weather", "dim_store", "store_id"),
        ("fact_daily_weather", "dim_date", "date")
    ]

    for fact, dimension, key in relationships:
        orphan_count = con.execute(f"""
            SELECT COUNT(*)
            FROM {fact} AS f
            LEFT JOIN {dimension} AS d
                ON f.{key} = d.{key}
            WHERE d.{key} IS NULL
        """).fetchone()[0]

        if orphan_count > 0:
            raise ValueError(
                f"{fact} -> {dimension}: "
                f"{orphan_count:,} orphan records"
            )

        print(f"{fact} -> {dimension}: Integrity passed")


# ====================
# Export processed data
# ====================

def export_processed_tables(con):
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    for table in TABLES:
        output_file = PROCESSED_DIR / f"{table}.parquet"
        temporary_file = PROCESSED_DIR / f"{table}.tmp.parquet"

        con.execute(f"""
            COPY {table}
            TO ?
            (FORMAT PARQUET, COMPRESSION ZSTD)
        """, [str(temporary_file)]).fetchall()

        expected_count = con.execute(
            f"SELECT COUNT(*) FROM {table}"
        ).fetchall()[0][0]

        actual_count = con.execute("""
            SELECT COUNT(*)
            FROM read_parquet(?)
        """, [str(temporary_file)]).fetchall()[0][0]

        if expected_count != actual_count:
            temporary_file.unlink(missing_ok=True)
            raise ValueError(
                f"{table}: Parquet export verification failed"
            )

        temporary_file.replace(output_file)

        size_mb = output_file.stat().st_size / (1024 ** 2)

        print(
            f"Exported {table}: "
            f"{actual_count:,} records | "
            f"{size_mb:.2f} MB"
        )

# =========================
# Transformation execution
# =========================

def transform_all(con):
    print("\nStarting data transformation...\n")

    create_combined_view(con)

    transform_dim_store(con)
    transform_dim_product(con)
    transform_dim_date(con)

    transform_fact_daily_sales(con)
    transform_fact_daily_weather(con)

    print("\nVerifying transformed tables...\n")

    verify_dimensions(con)
    verify_facts(con)
    verify_referential_integrity(con)

    print("\nExporting processed tables...\n")

    export_processed_tables(con)

    print("\nAll transformations completed successfully.")


if __name__ == "__main__":
    with create_connection() as con:
        # validate_all(con)
        transform_all(con)
