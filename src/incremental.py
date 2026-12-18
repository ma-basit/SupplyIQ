import duckdb
from psycopg import sql

from src.config import PROCESSED_DIR
from src.loading import (
    create_pg_connection,
    verify_loaded_tables,
    verify_processed_files,
    verify_sales_metrics,
)

BASELINE_DATE = "2025-07-13"

FACT_TABLES = {
    "fact_daily_sales": {
        "columns": (
            "store_id", "product_id", "date",
            "sale_amount", "stockout_hours",
            "discount", "activity_flag"
        ),
        "keys": ("store_id", "product_id", "date")
    },
    "fact_daily_weather": {
        "columns": (
            "store_id", "date", "precipitation",
            "avg_temperature", "avg_humidity",
            "avg_wind_level"
        ),
        "keys": ("store_id", "date")
    }
}


def reset_to_baseline(conn):
    with conn.transaction():
        with conn.cursor() as cur:
            for table in FACT_TABLES:
                cur.execute(
                    sql.SQL("""
                        DELETE FROM {}
                        WHERE date > %s
                    """).format(
                        sql.Identifier("warehouse", table)
                    ),
                    (BASELINE_DATE,)
                )

                print(
                    f"{table}: "
                    f"{cur.rowcount:,} records removed"
                )

    print("Training baseline restored")


def get_watermark(conn):
    with conn.cursor() as cur:
        cur.execute("""
            SELECT LEAST(
                (SELECT MAX(date)
                 FROM warehouse.fact_daily_sales),
                (SELECT MAX(date)
                 FROM warehouse.fact_daily_weather)
            )
        """)

        watermark = cur.fetchone()[0]

    if watermark is None:
        raise ValueError("Warehouse baseline is missing")

    return watermark


def get_pending_dates(con, watermark):
    path = PROCESSED_DIR / "fact_daily_sales.parquet"

    return [
        row[0]
        for row in con.execute("""
            SELECT DISTINCT date
            FROM read_parquet(?)
            WHERE date > ?
            ORDER BY date
        """, [str(path), watermark]).fetchall()
    ]


def load_daily_batch(con, cur, table, batch_date):
    config = FACT_TABLES[table]
    columns = config["columns"]
    keys = config["keys"]

    path = PROCESSED_DIR / f"{table}.parquet"

    records = con.execute(f"""
        SELECT {", ".join(columns)}
        FROM read_parquet(?)
        WHERE date = ?
    """, [str(path), batch_date]).fetchall()

    if not records:
        raise ValueError(
            f"{table}: No records for {batch_date}"
        )

    query = sql.SQL("""
        INSERT INTO {} ({})
        VALUES ({})
        ON CONFLICT ({}) DO NOTHING
    """).format(
        sql.Identifier("warehouse", table),
        sql.SQL(", ").join(map(sql.Identifier, columns)),
        sql.SQL(", ").join(
            sql.Placeholder() for _ in columns
        ),
        sql.SQL(", ").join(map(sql.Identifier, keys))
    )

    cur.executemany(query, records)

    print(
        f"{table}: {cur.rowcount:,} inserted, "
        f"{len(records) - cur.rowcount:,} skipped"
    )


def run_incremental():
    expected_counts = verify_processed_files()

    with create_pg_connection() as conn:
        with duckdb.connect() as con:

            watermark = get_watermark(conn)
            conn.commit()

            print(f"\nCurrent watermark: {watermark}")

            pending_dates = get_pending_dates(
                con, watermark
            )

            if not pending_dates:
                print("No new records to load")

            for batch_date in pending_dates:
                print(f"\nProcessing batch: {batch_date}")

                with conn.transaction():
                    with conn.cursor() as cur:
                        for table in FACT_TABLES:
                            load_daily_batch(
                                con, cur, table, batch_date
                            )

                print(f"Batch committed: {batch_date}")

        with conn.cursor() as cur:
            verify_loaded_tables(cur, expected_counts)
            verify_sales_metrics(cur)

    print("\nIncremental loading completed successfully")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--reset",
        action="store_true",
        help="Restore training baseline before replay"
    )

    args = parser.parse_args()

    if args.reset:
        with create_pg_connection() as conn:
            reset_to_baseline(conn)

    run_incremental()