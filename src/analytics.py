
import pandas as pd

from src.loading import create_pg_connection


def query_dataframe(query, params=None):
    with create_pg_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(query, params)

            columns = [
                column.name for column in cur.description
            ]

            return pd.DataFrame(
                cur.fetchall(),
                columns=columns
            )


# =========================
# Executive KPIs
# =========================

def get_overall_kpis():
    return query_dataframe("""
        SELECT
            COUNT(*) AS observations,
            COUNT(DISTINCT store_id) AS stores,
            COUNT(DISTINCT product_id) AS products,
            COUNT(DISTINCT (store_id, product_id))
                AS store_product_pairs,
            SUM(sale_amount) AS total_sales,
            AVG(sale_amount) AS avg_daily_sales,
            SUM(stockout_hours) AS total_stockout_hours,
            AVG(stockout_flag) * 100
                AS stockout_rate_pct,
            AVG(availability_rate) * 100
                AS availability_rate_pct
        FROM analytics.v_daily_sales
    """)


# =========================
# Sales performance
# =========================

def get_daily_kpis():
    return query_dataframe("""
        SELECT *
        FROM analytics.v_daily_kpis
        ORDER BY date
    """)


def get_monthly_performance():
    return query_dataframe("""
        SELECT *
        FROM analytics.v_monthly_performance
        ORDER BY month
    """)


def get_store_performance():
    return query_dataframe("""
        SELECT *
        FROM analytics.v_store_performance
        ORDER BY stockout_rate_pct DESC
    """)


def get_product_performance():
    return query_dataframe("""
        SELECT *
        FROM analytics.v_product_performance
        ORDER BY stockout_rate_pct DESC
    """)


def get_weekday_patterns():
    return query_dataframe("""
        SELECT *
        FROM analytics.v_weekday_patterns
        ORDER BY weekday, holiday_flag
    """)


# =========================
# Inventory risk
# =========================

def get_inventory_risk(min_days=30, limit=100):
    return query_dataframe("""
        SELECT *
        FROM analytics.v_inventory_risk
        WHERE observed_days >= %s
        ORDER BY
            stockout_rate_pct DESC,
            avg_stockout_hours DESC
        LIMIT %s
    """, (min_days, limit))


def get_recent_inventory_risk(days=30, limit=100):
    return query_dataframe("""
        WITH cutoff AS (
            SELECT MAX(date) AS latest_date
            FROM warehouse.fact_daily_sales
        )
        SELECT
            store_id,
            product_id,
            COUNT(*) AS observed_days,
            AVG(sale_amount) AS avg_daily_sales,
            AVG(stockout_flag) * 100
                AS stockout_rate_pct,
            AVG(stockout_hours) AS avg_stockout_hours,
            AVG(availability_rate) * 100
                AS availability_rate_pct
        FROM analytics.v_daily_sales
        CROSS JOIN cutoff
        WHERE date > latest_date - %s
        GROUP BY store_id, product_id
        HAVING COUNT(*) >= %s
        ORDER BY
            stockout_rate_pct DESC,
            avg_stockout_hours DESC
        LIMIT %s
    """, (days, max(1, days // 2), limit))


# =========================
# Promotional analytics
# =========================

def get_promotion_analysis(min_observations=30):
    return query_dataframe("""
        SELECT
            p.product_id,
            p.observations AS promo_observations,
            r.observations AS regular_observations,
            p.avg_sales AS promo_avg_sales,
            r.avg_sales AS regular_avg_sales,
            p.avg_discount_factor,
            100.0 * (p.avg_sales - r.avg_sales)
                / NULLIF(r.avg_sales, 0)
                AS observed_sales_difference_pct,
            p.stockout_rate_pct AS promo_stockout_rate,
            r.stockout_rate_pct AS regular_stockout_rate
        FROM analytics.v_promotion_performance p
        JOIN analytics.v_promotion_performance r
            ON p.product_id = r.product_id
        WHERE p.activity_flag = TRUE
            AND r.activity_flag = FALSE
            AND p.observations >= %s
            AND r.observations >= %s
            AND r.avg_sales > 0
        ORDER BY observed_sales_difference_pct DESC
    """, (min_observations, min_observations))


# =========================
# Weather analytics
# =========================

def get_weather_analysis():
    return query_dataframe("""
        SELECT
            product_id,
            COUNT(*) AS observations,
            CORR(sale_amount, avg_temperature)
                AS temperature_correlation,
            CORR(sale_amount, precipitation)
                AS precipitation_correlation,
            CORR(sale_amount, avg_humidity)
                AS humidity_correlation
        FROM analytics.v_daily_sales
        WHERE stockout_hours = 0
            AND avg_temperature IS NOT NULL
        GROUP BY product_id
        HAVING COUNT(*) >= 100
        ORDER BY product_id
    """)


# =========================
# Stockout impact analysis
# =========================

def get_stockout_analysis():
    return query_dataframe("""
        SELECT
            CASE
                WHEN stockout_hours = 0 THEN '0 hours'
                WHEN stockout_hours <= 4 THEN '1-4 hours'
                WHEN stockout_hours <= 8 THEN '5-8 hours'
                WHEN stockout_hours <= 12 THEN '9-12 hours'
                ELSE '13-16 hours'
            END AS stockout_group,
            COUNT(*) AS observations,
            AVG(sale_amount) AS avg_sales,
            AVG(stockout_hours) AS avg_stockout_hours
        FROM analytics.v_daily_sales
        GROUP BY 1
        ORDER BY MIN(stockout_hours)
    """)


# =========================
# Module verification
# =========================

if __name__ == "__main__":
    functions = {
        "Overall KPIs": get_overall_kpis,
        "Daily KPIs": get_daily_kpis,
        "Monthly performance": get_monthly_performance,
        "Store performance": get_store_performance,
        "Product performance": get_product_performance,
        "Weekday patterns": get_weekday_patterns,
        "Historical inventory risk": get_inventory_risk,
        "Recent inventory risk": get_recent_inventory_risk,
        "Promotion analysis": get_promotion_analysis,
        "Weather analysis": get_weather_analysis,
        "Stockout analysis": get_stockout_analysis
    }

    for name, function in functions.items():
        print(f"\n--- {name} ---")

        df = function()

        print(f"Returned records: {len(df):,}")
        print(df.head(3).to_string(index=False))

    print("\nAll analytical queries executed successfully.")
