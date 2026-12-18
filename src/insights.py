"""Generate deterministic business findings from training-period warehouse data."""

import json
import math
from decimal import Decimal
from pathlib import Path

from src.analytics import query_dataframe
from src.config import BASE_DIR

TRAINING_END = "2025-07-13"
REPORT_DIR = BASE_DIR / "reports"


def load_business_metrics():
    """Query compact summary tables without reading raw rows into Python."""
    end = TRAINING_END
    queries = {
        "kpis": (
            """
            SELECT MIN(date) AS start_date, MAX(date) AS end_date,
                   COUNT(*) AS observations,
                   COUNT(DISTINCT store_id) AS stores,
                   COUNT(DISTINCT product_id) AS products,
                   COUNT(DISTINCT (store_id, product_id)) AS store_product_pairs,
                   AVG((stockout_hours > 0)::INT) * 100 AS stockout_day_pct,
                   SUM(stockout_hours) * 100.0
                       / NULLIF(COUNT(*) * 16, 0) AS unavailable_hour_pct,
                   AVG((16.0 - stockout_hours) / 16.0) * 100
                       AS availability_pct,
                   SUM(sale_amount) AS normalized_sales_sum
            FROM analytics.v_daily_sales
            WHERE date <= %s
            """,
            (end,),
        ),
        "stores": (
            """
            SELECT store_id, city_id, COUNT(*) AS observations,
                   AVG((stockout_hours > 0)::INT) * 100 AS stockout_day_pct,
                   SUM(stockout_hours) * 100.0
                       / NULLIF(COUNT(*) * 16, 0) AS unavailable_hour_pct,
                   AVG((16.0 - stockout_hours) / 16.0) * 100 AS availability_pct
            FROM analytics.v_daily_sales
            WHERE date <= %s
            GROUP BY store_id, city_id
            HAVING COUNT(*) >= 100
            ORDER BY stockout_day_pct DESC, observations DESC
            LIMIT 10
            """,
            (end,),
        ),
        "products": (
            """
            SELECT product_id, first_category_id, COUNT(*) AS observations,
                   AVG((stockout_hours > 0)::INT) * 100 AS stockout_day_pct,
                   SUM(stockout_hours) * 100.0
                       / NULLIF(COUNT(*) * 16, 0) AS unavailable_hour_pct,
                   AVG((16.0 - stockout_hours) / 16.0) * 100 AS availability_pct
            FROM analytics.v_daily_sales
            WHERE date <= %s
            GROUP BY product_id, first_category_id
            HAVING COUNT(*) >= 100
            ORDER BY stockout_day_pct DESC, observations DESC
            LIMIT 10
            """,
            (end,),
        ),
        "persistent_pairs": (
            """
            SELECT store_id, product_id, COUNT(*) AS observed_days,
                   AVG((stockout_hours > 0)::INT) * 100 AS stockout_day_pct,
                   SUM(stockout_hours) * 100.0
                       / NULLIF(COUNT(*) * 16, 0) AS unavailable_hour_pct,
                   AVG((16.0 - stockout_hours) / 16.0) * 100 AS availability_pct
            FROM analytics.v_daily_sales
            WHERE date <= %s
            GROUP BY store_id, product_id
            HAVING COUNT(*) >= 180
            ORDER BY stockout_day_pct DESC, unavailable_hour_pct DESC
            LIMIT 20
            """,
            (end,),
        ),
        "weekdays": (
            """
            SELECT weekday, holiday_flag, COUNT(*) AS observations,
                   AVG(sale_amount) AS mean_normalized_sales,
                   AVG((stockout_hours > 0)::INT) * 100 AS stockout_day_pct,
                   AVG((16.0 - stockout_hours) / 16.0) * 100 AS availability_pct
            FROM analytics.v_daily_sales
            WHERE date <= %s
            GROUP BY weekday, holiday_flag
            ORDER BY weekday, holiday_flag
            """,
            (end,),
        ),
        "product_calendar": (
            """
            WITH bucket AS (
                SELECT product_id, weekday, holiday_flag,
                       COUNT(*) AS observations,
                       AVG(sale_amount) AS avg_sales
                FROM analytics.v_daily_sales
                WHERE date <= %s
                GROUP BY product_id, weekday, holiday_flag
            ),
            product_mean AS (
                SELECT product_id, AVG(sale_amount) AS avg_sales
                FROM analytics.v_daily_sales
                WHERE date <= %s
                GROUP BY product_id
            )
            SELECT b.product_id, b.weekday, b.holiday_flag,
                   b.observations, b.avg_sales,
                   b.avg_sales / NULLIF(m.avg_sales, 0) AS sales_index
            FROM bucket b
            JOIN product_mean m USING (product_id)
            WHERE b.observations >= 10 AND m.avg_sales > 0
            """,
            (end, end),
        ),
        "monthly": (
            """
            SELECT DATE_TRUNC('month', date)::DATE AS month,
                   COUNT(DISTINCT date) AS observed_days,
                   EXTRACT(DAY FROM
                       DATE_TRUNC('month', date) + INTERVAL '1 month - 1 day'
                   )::INT AS days_in_month,
                   AVG(sale_amount) AS mean_normalized_sales,
                   AVG((16.0 - stockout_hours) / 16.0) * 100 AS availability_pct
            FROM analytics.v_daily_sales
            WHERE date <= %s
            GROUP BY DATE_TRUNC('month', date)
            HAVING COUNT(DISTINCT date) = EXTRACT(DAY FROM
                DATE_TRUNC('month', date) + INTERVAL '1 month - 1 day')
            ORDER BY month
            """,
            (end,),
        ),
        "variable_products": (
            """
            SELECT s.product_id, p.first_category_id, COUNT(*) AS observations,
                   AVG(s.sale_amount) AS avg_sales,
                   STDDEV_POP(s.sale_amount) AS sales_std,
                   STDDEV_POP(s.sale_amount)
                       / NULLIF(AVG(s.sale_amount), 0)
                       AS coefficient_of_variation
            FROM warehouse.fact_daily_sales s
            JOIN warehouse.dim_product p USING (product_id)
            WHERE s.date <= %s
            GROUP BY s.product_id, p.first_category_id
            HAVING COUNT(*) >= 100
            ORDER BY coefficient_of_variation DESC NULLS LAST
            LIMIT 10
            """,
            (end,),
        ),
        "promotions": (
            """
            WITH product_activity AS (
                SELECT product_id, activity_flag, COUNT(*) AS observations,
                       AVG(sale_amount) AS avg_sales
                FROM analytics.v_daily_sales
                WHERE date <= %s AND stockout_hours = 0
                GROUP BY product_id, activity_flag
            )
            SELECT p.product_id, p.observations AS promo_observations,
                   r.observations AS regular_observations,
                   p.avg_sales AS promo_available_avg_sales,
                   r.avg_sales AS regular_available_avg_sales,
                   100.0 * (p.avg_sales - r.avg_sales)
                       / NULLIF(r.avg_sales, 0) AS observed_difference_pct
            FROM product_activity p
            JOIN product_activity r USING (product_id)
            WHERE p.activity_flag AND NOT r.activity_flag
              AND p.observations >= 30 AND r.observations >= 30
              AND r.avg_sales > 0
            ORDER BY observed_difference_pct DESC
            """,
            (end,),
        ),
        "weather": (
            """
            SELECT product_id, COUNT(*) AS observations,
                   CORR(sale_amount, avg_temperature) AS temperature_corr,
                   CORR(sale_amount, precipitation) AS precipitation_corr,
                   CORR(sale_amount, avg_humidity) AS humidity_corr
            FROM analytics.v_daily_sales
            WHERE date <= %s AND stockout_hours = 0
              AND avg_temperature IS NOT NULL
            GROUP BY product_id
            HAVING COUNT(*) >= 100
            """,
            (end,),
        ),
        "stockout_duration": (
            """
            WITH product_band AS (
                SELECT product_id,
                       CASE
                         WHEN stockout_hours = 0 THEN '0'
                         WHEN stockout_hours <= 4 THEN '1-4'
                         WHEN stockout_hours <= 8 THEN '5-8'
                         WHEN stockout_hours <= 12 THEN '9-12'
                         ELSE '13-16'
                       END AS duration_band,
                       MIN(stockout_hours) AS order_key,
                       COUNT(*) AS observations,
                       AVG(sale_amount) AS avg_sales,
                       AVG(stockout_hours) AS avg_stockout_hours
                FROM analytics.v_daily_sales
                WHERE date <= %s
                GROUP BY product_id, duration_band
                HAVING COUNT(*) >= 30
            ),
            with_baseline AS (
                SELECT current.product_id, current.duration_band,
                       current.order_key, current.observations,
                       current.avg_stockout_hours,
                       current.avg_sales / NULLIF(baseline.avg_sales, 0)
                           AS sales_index
                FROM product_band current
                JOIN product_band baseline
                  ON current.product_id = baseline.product_id
                 AND baseline.duration_band = '0'
            )
            SELECT duration_band, MIN(order_key) AS order_key,
                   COUNT(*) AS matched_products,
                   SUM(observations) AS observations,
                   PERCENTILE_CONT(0.5) WITHIN GROUP
                       (ORDER BY sales_index) AS median_within_product_sales_index,
                   AVG(avg_stockout_hours) AS mean_stockout_hours
            FROM with_baseline
            WHERE sales_index IS NOT NULL
            GROUP BY duration_band
            ORDER BY order_key
            """,
            (end,),
        ),
    }
    metrics = {}
    for name, (query, params) in queries.items():
        result = query_dataframe(query, params)
        metrics[name] = (
            result.iloc[0].to_dict() if name == "kpis" else result
        )
    return metrics


def _number(value, digits=2):
    if value is None:
        return "not available"
    try:
        if math.isnan(float(value)):
            return "not available"
        return f"{float(value):,.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def build_business_report(metrics):
    """Render metric-backed observations with explicit interpretation limits."""
    kpis = metrics["kpis"]
    lines = [
        "# SupplyIQ business analytics",
        "",
        f"Training data only, through {kpis['end_date']}; the final evaluation "
        "period is excluded.",
        "",
        "## Coverage and availability",
        "",
        f"- {int(kpis['observations']):,} store-product-day observations across "
        f"{int(kpis['stores']):,} stores, {int(kpis['products']):,} products, "
        f"and {int(kpis['store_product_pairs']):,} observed pairs.",
        f"- A stockout was recorded on {_number(kpis['stockout_day_pct'])}% of "
        "observed product-days.",
        f"- {_number(kpis['unavailable_hour_pct'])}% of monitored hours were "
        "unavailable; this is distinct from stockout-day frequency.",
        f"- Mean hourly availability was {_number(kpis['availability_pct'])}%.",
        "",
        "## Recurring availability problems",
        "",
    ]
    if not metrics["stores"].empty:
        row = metrics["stores"].iloc[0]
        lines.append(
            f"- Among stores with at least 100 observations, store "
            f"{int(row.store_id)} had the highest stockout-day frequency "
            f"({_number(row.stockout_day_pct)}%; {int(row.observations):,} "
            "observations)."
        )
    if not metrics["products"].empty:
        row = metrics["products"].iloc[0]
        lines.append(
            f"- Among products with at least 100 observations, product "
            f"{int(row.product_id)} had the highest stockout-day frequency "
            f"({_number(row.stockout_day_pct)}%; {int(row.observations):,} "
            "observations)."
        )
    if not metrics["persistent_pairs"].empty:
        row = metrics["persistent_pairs"].iloc[0]
        lines.append(
            f"- The highest-ranked repeatedly observed pair was store "
            f"{int(row.store_id)} / product {int(row.product_id)} "
            f"({int(row.observed_days):,} observed days, "
            f"{_number(row.stockout_day_pct)}% stockout days)."
        )
    lines.extend(["", "## Calendar, promotion and variability", ""])
    if not metrics["product_calendar"].empty:
        weekday = metrics["product_calendar"].groupby("weekday")[
            "sales_index"
        ].median()
        low, high = weekday.idxmin(), weekday.idxmax()
        lines.append(
            f"- The median within-product weekday sales index ranged from "
            f"weekday {int(low)} ({_number(weekday.loc[low], 3)}) to weekday "
            f"{int(high)} ({_number(weekday.loc[high], 3)}); 1.0 is each "
            "product's own training-period mean. ISO weekday numbering is "
            "used (Monday=1)."
        )
    lines.append(
        f"- {len(metrics['monthly']):,} complete calendar months are included "
        "in month-to-month comparisons; partial months are omitted."
    )
    if not metrics["promotions"].empty:
        promo_differences = metrics["promotions"]["observed_difference_pct"]
        median_difference = promo_differences.median()
        positive_share = (promo_differences > 0).mean() * 100
        lines.append(
            f"- Across {len(promo_differences):,} products with at least 30 "
            f"available observations in each promotion group, the median "
            f"within-product observed-sales difference was "
            f"{_number(median_difference)}%; { _number(positive_share) }% "
            "had a positive difference. This is observational, not a causal "
            "promotion effect."
        )
    if not metrics["variable_products"].empty:
        row = metrics["variable_products"].iloc[0]
        lines.append(
            f"- Product {int(row.product_id)} had the largest coefficient of "
            f"variation among products with at least 100 observations "
            f"({_number(row.coefficient_of_variation)}). Relative variability "
            "is useful because normalized product scales differ."
        )
    if not metrics["stockout_duration"].empty:
        duration = metrics["stockout_duration"]
        nonzero = duration[duration.duration_band != "0"]
        if not nonzero.empty:
            row = nonzero.loc[
                nonzero.median_within_product_sales_index.idxmin()
            ]
            lines.append(
                f"- The lowest median observed-sales index across stockout "
                f"duration bands was {_number(row.median_within_product_sales_index, 3)} "
                f"for {row.duration_band} stockout hours, relative to each "
                "matched product's own no-stockout mean. This is descriptive "
                "and affected by censored sales."
            )
    if not metrics["weather"].empty:
        weather = metrics["weather"].melt(
            id_vars=["product_id", "observations"],
            value_vars=[
                "temperature_corr",
                "precipitation_corr",
                "humidity_corr",
            ],
            var_name="weather_measure",
            value_name="correlation",
        ).dropna(subset=["correlation"])
        if not weather.empty:
            row = weather.loc[weather.correlation.abs().idxmax()]
            lines.append(
                f"- The strongest absolute within-product weather correlation "
                f"was {_number(row.correlation, 3)} ({row.weather_measure}, "
                f"product {int(row.product_id)}; "
                f"{int(row.observations):,} observations). Correlation is "
                "descriptive, not causal."
            )
    lines.extend(
        [
            "",
            "## Operational interpretation",
            "",
            "- Review recurring high-stockout store-product pairs with local "
            "availability and replenishment teams. On-hand inventory, lead "
            "times and costs are not available, so exact order quantities "
            "cannot be justified.",
            "- `sale_amount` is globally normalized observed sales, not "
            "revenue, physical units or unconstrained demand. Stockouts censor "
            "demand; missing store-product dates are not treated as zero.",
            "- Promotion, weather and calendar comparisons are hypotheses for "
            "follow-up, not causal estimates.",
            "- Findings describe this dataset's observed coverage, not the "
            "retailer's complete operations.",
            "",
        ]
    )
    return "\n".join(lines)


def _jsonable(value):
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_jsonable(item) for item in value]
    if hasattr(value, "isoformat"):
        return value.isoformat()
    if hasattr(value, "item"):
        return _jsonable(value.item())
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_business_report(output_dir=REPORT_DIR):
    """Write the computed report and compact metric tables to disk."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics = load_business_metrics()
    report = build_business_report(metrics)
    (output_dir / "BUSINESS_INSIGHTS.md").write_text(
        report, encoding="utf-8"
    )
    payload = {
        name: (
            _jsonable(data)
            if name == "kpis"
            else _jsonable(data.to_dict(orient="records"))
        )
        for name, data in metrics.items()
    }
    (output_dir / "business_metrics.json").write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return report


if __name__ == "__main__":
    print(write_business_report())
