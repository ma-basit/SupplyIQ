"""Deterministic, explainable stock-availability decision support."""

import json

import pandas as pd

from src.config import BASE_DIR
from src.forecasting import ARTIFACT_DIR, EVALUATION_END, EVALUATION_START, KEYS

FORECAST_ORIGIN = pd.Timestamp("2025-07-13")
RISK_THRESHOLDS = {
    "high_score": 0.35,
    "medium_score": 0.18,
    "high_stockout_frequency": 0.50,
    "high_unavailability": 0.30,
    "high_availability_floor": 0.70,
    "medium_forecast_pressure": 1.25,
    "medium_availability_floor": 0.90,
}
RECOMMENDATION_PATH = ARTIFACT_DIR / "operational_recommendations.csv.gz"
REPORT_PATH = BASE_DIR / "reports" / "OPERATIONAL_RECOMMENDATIONS.md"


def load_recent_risk():
    """Return observed historical stockout and availability indicators."""
    from src.analytics import query_dataframe

    return query_dataframe(
        """
        SELECT store_id, product_id,
               COUNT(*) FILTER (
                   WHERE date >= %s::DATE - INTERVAL '55 days'
               ) AS historical_observed_days,
               AVG((stockout_hours > 0)::INT) FILTER (
                   WHERE date >= %s::DATE - INTERVAL '55 days'
               ) AS historical_stockout_frequency,
               AVG(sale_amount) FILTER (
                   WHERE date >= %s::DATE - INTERVAL '55 days'
               ) AS historical_avg_daily_sales,
               COUNT(*) FILTER (
                   WHERE date >= %s::DATE - INTERVAL '27 days'
               ) AS recent_observed_days,
               AVG((16.0 - stockout_hours) / 16.0) FILTER (
                   WHERE date >= %s::DATE - INTERVAL '27 days'
               ) AS recent_availability,
               MAX(date) AS last_observed_date
        FROM warehouse.fact_daily_sales
        WHERE date BETWEEN %s::DATE - INTERVAL '55 days' AND %s::DATE
        GROUP BY store_id, product_id
        HAVING COUNT(*) FILTER (
            WHERE date >= %s::DATE - INTERVAL '27 days'
        ) > 0
        """,
        (
            FORECAST_ORIGIN.date(),
            FORECAST_ORIGIN.date(),
            FORECAST_ORIGIN.date(),
            FORECAST_ORIGIN.date(),
            FORECAST_ORIGIN.date(),
            FORECAST_ORIGIN.date(),
            FORECAST_ORIGIN.date(),
            FORECAST_ORIGIN.date(),
        ),
    )


def build_recommendations(historical_risk, forecast_predictions, thresholds=None):
    """Combine measured recent availability and forecast pressure into actions."""
    thresholds = thresholds or RISK_THRESHOLDS
    risk_required = {
        *KEYS,
        "historical_observed_days",
        "historical_stockout_frequency",
        "historical_avg_daily_sales",
        "recent_observed_days",
        "recent_availability",
        "last_observed_date",
    }
    forecast_required = {
        *KEYS,
        "date",
        "horizon",
        "selected_prediction",
    }
    if not risk_required.issubset(historical_risk.columns):
        raise ValueError(
            f"Historical risk is missing columns: "
            f"{sorted(risk_required.difference(historical_risk.columns))}"
        )
    if not forecast_required.issubset(forecast_predictions.columns):
        raise ValueError(
            f"Forecasts are missing columns: "
            f"{sorted(forecast_required.difference(forecast_predictions.columns))}"
        )
    if historical_risk.duplicated(KEYS).any():
        raise ValueError("Historical risk must contain one row per store-product")
    if forecast_predictions.duplicated(KEYS + ["date"]).any():
        raise ValueError("Forecasts must contain one row per pair and date")

    forecasts = forecast_predictions.rename(
        columns={
            "date": "forecast_date",
            "selected_prediction": "predicted_sales",
        }
    ).copy()
    forecasts["forecast_date"] = pd.to_datetime(forecasts["forecast_date"])
    horizon_summary = forecasts.groupby(KEYS, as_index=False).agg(
        forecast_horizon_days=("horizon", "max"),
        forecast_sales_7d=("predicted_sales", "sum"),
    )
    risk = historical_risk.copy()
    risk["historical_stockout_frequency"] = pd.to_numeric(
        risk["historical_stockout_frequency"], errors="coerce"
    )
    risk["recent_availability"] = pd.to_numeric(
        risk["recent_availability"], errors="coerce"
    )
    risk["historical_avg_daily_sales"] = pd.to_numeric(
        risk["historical_avg_daily_sales"], errors="coerce"
    )
    risk["risk_score"] = (
        0.6 * risk["historical_stockout_frequency"].clip(0, 1)
        + 0.4 * (1 - risk["recent_availability"].clip(0, 1))
    )
    forecast_pairs = forecasts[KEYS].drop_duplicates()
    risk = risk.merge(
        forecast_pairs, on=KEYS, how="inner", validate="one_to_one"
    ).merge(horizon_summary, on=KEYS, how="left", validate="one_to_one")
    missing_risk_pairs = forecast_pairs.merge(
        risk[KEYS], on=KEYS, how="left", indicator=True
    )
    if missing_risk_pairs["_merge"].ne("both").any():
        raise ValueError("Some forecast pairs do not have historical risk data")

    denominator = (
        risk["historical_avg_daily_sales"] * risk["forecast_horizon_days"]
    )
    risk["forecast_pressure_ratio"] = (
        risk["forecast_sales_7d"] / denominator.where(denominator > 0)
    )
    recommendations = forecasts.merge(
        risk[
            KEYS
            + [
                "historical_observed_days",
                "historical_stockout_frequency",
                "historical_avg_daily_sales",
                "recent_observed_days",
                "recent_availability",
                "last_observed_date",
                "forecast_horizon_days",
                "risk_score",
                "forecast_pressure_ratio",
            ]
        ],
        on=KEYS,
        how="left",
        validate="many_to_one",
    )
    frequency = recommendations["historical_stockout_frequency"]
    availability = recommendations["recent_availability"]
    pressure = recommendations["forecast_pressure_ratio"]
    high = (
        recommendations["risk_score"].ge(thresholds["high_score"])
        | frequency.ge(thresholds["high_stockout_frequency"])
        | (1 - availability).ge(thresholds["high_unavailability"])
        | availability.lt(thresholds["high_availability_floor"])
    )
    medium = (
        recommendations["risk_score"].ge(thresholds["medium_score"])
        | (
            pressure.ge(thresholds["medium_forecast_pressure"])
            & availability.lt(thresholds["medium_availability_floor"])
        )
    )
    recommendations["risk_category"] = "low"
    recommendations.loc[medium, "risk_category"] = "medium"
    recommendations.loc[high, "risk_category"] = "high"
    recommendations["risk_score_type"] = "heuristic indicator; not calibrated probability"
    recommendations["explanation"] = recommendations.apply(
        _explanation, axis=1
    )
    recommendations["suggested_action"] = recommendations["risk_category"].map(
        {
            "high": (
                "Review shelf availability, recent receiving and replenishment "
                "execution; confirm on-hand stock in the store system."
            ),
            "medium": (
                "Monitor availability and check the next replenishment cycle."
            ),
            "low": "Continue routine availability monitoring.",
        }
    )
    recommendations["forecast_horizon"] = recommendations.apply(
        lambda row: (
            f"{row.forecast_date.date()} (day {int(row.horizon)} "
            f"of {int(row.forecast_horizon_days)})"
        ),
        axis=1,
    )
    order = {"high": 0, "medium": 1, "low": 2}
    recommendations["_risk_order"] = recommendations["risk_category"].map(order)
    recommendations = recommendations.sort_values(
        ["_risk_order", "risk_score", "forecast_pressure_ratio"],
        ascending=[True, False, False],
        na_position="last",
    ).drop(columns="_risk_order")
    return recommendations.reset_index(drop=True)


def _explanation(row):
    stockout_pct = row.historical_stockout_frequency * 100
    availability_pct = row.recent_availability * 100
    pressure = row.forecast_pressure_ratio
    parts = [
        f"Stockouts occurred on {stockout_pct:.1f}% of the "
        f"{int(row.historical_observed_days)} historical observations.",
        f"Recent availability was {availability_pct:.1f}% over "
        f"{int(row.recent_observed_days)} observed days.",
    ]
    if pd.notna(pressure):
        parts.append(
            f"Seven-day observed-sales forecast is {pressure:.2f}x the "
            "recent daily-sales baseline."
        )
    return " ".join(parts)


def write_recommendations():
    """Persist pair-by-day recommendations and a compact factual summary."""
    source_path = ARTIFACT_DIR / "evaluation_predictions.csv.gz"
    if not source_path.is_file():
        raise FileNotFoundError(
            f"Forecast output is missing: {source_path}. Run forecasting first."
        )
    forecasts = pd.read_csv(source_path, parse_dates=["date"])
    historical = load_recent_risk()
    recommendations = build_recommendations(historical, forecasts)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    recommendations.to_csv(
        RECOMMENDATION_PATH, index=False, compression="gzip"
    )
    summary = recommendations.groupby("risk_category").size().to_dict()
    summary_payload = {
        "forecast_origin": FORECAST_ORIGIN.date().isoformat(),
        "forecast_start": EVALUATION_START.date().isoformat(),
        "forecast_end": EVALUATION_END.date().isoformat(),
        "unit": "pair-days",
        "counts_by_risk_category": summary,
        "thresholds": RISK_THRESHOLDS,
        "risk_score_type": "heuristic indicator; not calibrated probability",
    }
    (ARTIFACT_DIR / "recommendation_summary.json").write_text(
        json.dumps(summary_payload, indent=2) + "\n",
        encoding="utf-8",
    )
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(
        "\n".join(
            [
                "# SupplyIQ operational recommendations",
                "",
                f"Forecast origin: {FORECAST_ORIGIN.date()}; forecast period: "
                f"{EVALUATION_START.date()} to {EVALUATION_END.date()}.",
                "",
                f"- High-priority pair-days: {summary.get('high', 0):,}",
                f"- Medium-priority pair-days: {summary.get('medium', 0):,}",
                f"- Low-priority pair-days: {summary.get('low', 0):,}",
                f"- Structured output: `{RECOMMENDATION_PATH.relative_to(BASE_DIR)}`",
                "",
                "Risk categories are deterministic prioritization heuristics, "
                "not calibrated probabilities or predicted stockouts. Forecasts "
                "are normalized observed-sales forecasts. The source does not "
                "provide on-hand inventory, procurement costs or supplier lead "
                "times; suggested actions are decision support, not purchase "
                "orders or exact replenishment quantities.",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return recommendations


if __name__ == "__main__":
    result = write_recommendations()
    print(result["risk_category"].value_counts().to_string())
