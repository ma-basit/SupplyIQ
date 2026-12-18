
import duckdb
import psycopg
import pyarrow.parquet as pq
from psycopg import sql

from src.config import DB_CONFIG, PROCESSED_DIR

SCHEMA = "warehouse"

TABLES = {
    "dim_store": (
        "store_id", "city_id"
    ),
    "dim_product": (
        "product_id", "management_group_id",
        "first_category_id", "second_category_id",
        "third_category_id"
    ),
    "dim_date": (
        "date", "year", "month", "quarter",
        "weekday", "holiday_flag"
    ),
    "fact_daily_sales": (
        "store_id", "product_id", "date",
        "sale_amount", "stockout_hours",
        "discount", "activity_flag"
    ),
    "fact_daily_weather": (
        "store_id", "date", "precipitation",
        "avg_temperature", "avg_humidity",
        "avg_wind_level"
    )
}

BATCH_SIZE = 50_000


# =========================
# PostgreSQL connectivity
# =========================

def create_pg_connection():
    return psycopg.connect(
        **DB_CONFIG,
        connect_timeout=10
    )


def verify_connection(conn):
    with conn.cursor() as cur:
        cur.execute("""
            SELECT current_database(), current_user
        """)

        database, user = cur.fetchone()

        print(f"Connected to database: {database}")
        print(f"Connected as: {user}")


# =========================
# Processed file validation
# =========================

def verify_processed_files():
    expected_counts = {}

    for table, columns in TABLES.items():
        path = PROCESSED_DIR / f"{table}.parquet"

        if not path.is_file():
            raise FileNotFoundError(
                f"Missing processed file: {path}"
            )

        parquet = pq.ParquetFile(path)

        if parquet.schema_arrow.names != list(columns):
            raise ValueError(
                f"{table}: Processed column mismatch"
            )

        count = parquet.metadata.num_rows

        if count == 0:
            raise ValueError(f"{table}: Empty processed file")

        expected_counts[table] = count

        print(f"{table}: {count:,} source records")

    return expected_counts


# =========================
# Warehouse preparation
# =========================

def prepare_warehouse(cur):
    table_names = sql.SQL(", ").join(
        sql.Identifier(SCHEMA, table)
        for table in TABLES
    )

    cur.execute(
        sql.SQL("TRUNCATE TABLE {}").format(table_names)
    )

    print("Warehouse prepared for full refresh")


# =========================
# Bulk data loading
# =========================

def load_table(cur, table, columns):
    path = PROCESSED_DIR / f"{table}.parquet"

    parquet = pq.ParquetFile(path)

    copy_query = sql.SQL(
        "COPY {} ({}) FROM STDIN"
    ).format(
        sql.Identifier(SCHEMA, table),
        sql.SQL(", ").join(
            sql.Identifier(column)
            for column in columns
        )
    )

    loaded = 0

    with cur.copy(copy_query) as copy:
        for batch in parquet.iter_batches(
            batch_size=BATCH_SIZE,
            columns=list(columns)
        ):
            values = [
                column.to_pylist()
                for column in batch.columns
            ]

            for row in zip(*values):
                copy.write_row(row)

            loaded += batch.num_rows

    print(f"{table}: {loaded:,} records loaded")

    return loaded


# =========================
# Post-load reconciliation
# =========================

def verify_loaded_tables(cur, expected_counts):
    for table, expected in expected_counts.items():
        cur.execute(
            sql.SQL("SELECT COUNT(*) FROM {}").format(
                sql.Identifier(SCHEMA, table)
            )
        )

        actual = cur.fetchone()[0]

        if actual != expected:
            raise ValueError(
                f"{table}: Count mismatch. "
                f"Expected={expected:,}, Actual={actual:,}"
            )

        print(f"{table}: {actual:,} records reconciled")


def verify_sales_metrics(cur):
    path = PROCESSED_DIR / "fact_daily_sales.parquet"

    with duckdb.connect() as con:
        expected_sales, expected_stockouts = con.execute("""
            SELECT
                SUM(sale_amount),
                SUM(stockout_hours)
            FROM read_parquet(?)
        """, [str(path)]).fetchone()

    cur.execute("""
        SELECT
            SUM(sale_amount),
            SUM(stockout_hours)
        FROM warehouse.fact_daily_sales
    """)

    actual_sales, actual_stockouts = cur.fetchone()

    tolerance = max(
        0.0001,
        abs(expected_sales) * 1e-9
    )

    if abs(expected_sales - actual_sales) > tolerance:
        raise ValueError("Sales reconciliation failed")

    if expected_stockouts != actual_stockouts:
        raise ValueError("Stockout reconciliation failed")

    print("Total sales reconciliation passed")
    print("Total stockout hours reconciliation passed")


# =========================
# Loading orchestration
# =========================

def load_all():
    print("\nValidating processed files...\n")

    expected_counts = verify_processed_files()

    print("\nConnecting to PostgreSQL...\n")

    with create_pg_connection() as conn:
        verify_connection(conn)

        with conn.cursor() as cur:
            prepare_warehouse(cur)

            print("\nLoading warehouse tables...\n")

            for table, columns in TABLES.items():
                loaded = load_table(cur, table, columns)

                if loaded != expected_counts[table]:
                    raise ValueError(
                        f"{table}: Loading count mismatch"
                    )

            print("\nReconciling warehouse data...\n")

            verify_loaded_tables(cur, expected_counts)
            verify_sales_metrics(cur)

        conn.commit()

    print("\nWarehouse loading completed successfully.")


if __name__ == "__main__":
    load_all()
