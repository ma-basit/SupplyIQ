"""Bounded read-only HTTP API for SupplyIQ analytics and saved forecasts."""

import json
import logging
from functools import lru_cache
from typing import Any, Optional

import pandas as pd
import psycopg
from fastapi import FastAPI, HTTPException, Query
from fastapi.encoders import jsonable_encoder
from pydantic import BaseModel

from src.analytics import query_dataframe
from src.forecasting import ARTIFACT_DIR, KEYS

logger = logging.getLogger(__name__)


class HealthResponse(BaseModel):
    status: str
    database: str


class KPIResponse(BaseModel):
    observations: int
    stores: int
    products: int
    store_product_pairs: int
    normalized_sales_sum: Optional[float] = None
    avg_normalized_sales: Optional[float] = None
    stockout_day_pct: Optional[float] = None
    unavailable_hour_pct: Optional[float] = None
    availability_pct: Optional[float] = None


class PageResponse(BaseModel):
    items: list[dict[str, Any]]
    limit: int
    offset: int
    count: int


app = FastAPI(
    title="SupplyIQ Retail Operations API",
    description=(
        "Read-only endpoints for historical normalized sales, availability, "
        "forecasts and decision-support recommendations."
    ),
    version="1.0.0",
)


def _filters(
    start_date,
    end_date,
    store_id,
    product_id,
    city_id,
    category_id,
    alias="v",
):
    if start_date and end_date and start_date > end_date:
        raise HTTPException(
            status_code=422, detail="start_date must be on or before end_date"
        )
    clauses = []
    params = []
    if start_date is not None:
        clauses.append(f"{alias}.date >= %s")
        params.append(start_date)
    if end_date is not None:
        clauses.append(f"{alias}.date <= %s")
        params.append(end_date)
    for column, value in (
        ("store_id", store_id),
        ("product_id", product_id),
        ("city_id", city_id),
        ("first_category_id", category_id),
    ):
        if value is not None:
            clauses.append(f"{alias}.{column} = %s")
            params.append(value)
    return (
        "WHERE " + " AND ".join(clauses) if clauses else "",
        tuple(params),
    )


def _rows(frame):
    return jsonable_encoder(frame.to_dict(orient="records"))


def _page(frame, limit, offset):
    rows = frame.iloc[offset : offset + limit]
    return {
        "items": _rows(rows),
        "limit": limit,
        "offset": offset,
        "count": len(rows),
    }


def _pair_ids(city_id=None, category_id=None, store_id=None, product_id=None):
    clauses = []
    params = []
    for column, value in (
        ("st.city_id", city_id),
        ("p.first_category_id", category_id),
        ("s.store_id", store_id),
        ("s.product_id", product_id),
    ):
        if value is not None:
            clauses.append(f"{column} = %s")
            params.append(value)
    where = "WHERE " + " AND ".join(clauses) if clauses else ""
    return query_dataframe(
        f"""
        SELECT DISTINCT s.store_id, s.product_id
        FROM warehouse.fact_daily_sales s
        JOIN warehouse.dim_store st USING (store_id)
        JOIN warehouse.dim_product p USING (product_id)
        {where}
        """,
        tuple(params),
    )


@lru_cache(maxsize=2)
def _cached_csv(path, modified_ns, date_column):
    return pd.read_csv(
        path, compression="gzip", parse_dates=[date_column]
    )


def _saved_csv(filename):
    path = ARTIFACT_DIR / filename
    if not path.is_file():
        raise HTTPException(
            status_code=503,
            detail=f"Saved output is unavailable: {filename}. Run the pipeline first.",
        )
    date_column = (
        "date"
        if filename == "evaluation_predictions.csv.gz"
        else "forecast_date"
    )
    return _cached_csv(
        str(path), path.stat().st_mtime_ns, date_column
    ).copy()


@app.get("/api/v1/health", response_model=HealthResponse)
def health():
    try:
        query_dataframe("SELECT 1 AS database_connected")
    except psycopg.Error as error:
        logger.exception("Database health check failed")
        raise HTTPException(
            status_code=503, detail="PostgreSQL is unavailable"
        ) from error
    return {"status": "ok", "database": "connected"}


@app.get("/api/v1/filters")
def filter_options():
    cities = query_dataframe(
        "SELECT DISTINCT city_id FROM warehouse.dim_store ORDER BY city_id"
    )
    stores = query_dataframe(
        "SELECT store_id, city_id FROM warehouse.dim_store ORDER BY store_id"
    )
    products = query_dataframe(
        """
        SELECT product_id, first_category_id
        FROM warehouse.dim_product ORDER BY product_id
        """
    )
    return {
        "cities": _rows(cities),
        "stores": _rows(stores),
        "products": _rows(products),
    }


@app.get("/api/v1/kpis", response_model=KPIResponse)
def executive_kpis(
    start_date: Optional[str] = Query(None, pattern=r"^\d{4}-\d{2}-\d{2}$"),
    end_date: Optional[str] = Query(None, pattern=r"^\d{4}-\d{2}-\d{2}$"),
    store_id: Optional[int] = None,
    product_id: Optional[int] = None,
    city_id: Optional[int] = None,
    category_id: Optional[int] = None,
):
    where, params = _filters(
        start_date, end_date, store_id, product_id, city_id, category_id
    )
    result = query_dataframe(
        f"""
        SELECT COUNT(*) AS observations,
               COUNT(DISTINCT store_id) AS stores,
               COUNT(DISTINCT product_id) AS products,
               COUNT(DISTINCT (store_id, product_id)) AS store_product_pairs,
               SUM(sale_amount) AS normalized_sales_sum,
               AVG(sale_amount) AS avg_normalized_sales,
               AVG((stockout_hours > 0)::INT) * 100 AS stockout_day_pct,
               SUM(stockout_hours) * 100.0
                   / NULLIF(COUNT(*) * 16, 0) AS unavailable_hour_pct,
               AVG((16.0 - stockout_hours) / 16.0) * 100
                   AS availability_pct
        FROM analytics.v_daily_sales v
        {where}
        """,
        params,
    )
    return jsonable_encoder(result.iloc[0].to_dict())


@app.get("/api/v1/stores", response_model=PageResponse)
def store_performance(
    start_date: Optional[str] = Query(None, pattern=r"^\d{4}-\d{2}-\d{2}$"),
    end_date: Optional[str] = Query(None, pattern=r"^\d{4}-\d{2}-\d{2}$"),
    city_id: Optional[int] = None,
    store_id: Optional[int] = None,
    product_id: Optional[int] = None,
    category_id: Optional[int] = None,
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0),
):
    where, params = _filters(
        start_date, end_date, store_id, product_id, city_id, category_id
    )
    frame = query_dataframe(
        f"""
        SELECT store_id, city_id, COUNT(*) AS observations,
               COUNT(DISTINCT date) AS observed_days,
               SUM(sale_amount) AS normalized_sales_sum,
               AVG((stockout_hours > 0)::INT) * 100 AS stockout_day_pct,
               AVG((16.0 - stockout_hours) / 16.0) * 100 AS availability_pct
        FROM analytics.v_daily_sales v
        {where}
        GROUP BY store_id, city_id
        ORDER BY stockout_day_pct DESC, store_id
        """,
        params,
    )
    return _page(frame, limit, offset)


@app.get("/api/v1/products", response_model=PageResponse)
def product_performance(
    start_date: Optional[str] = Query(None, pattern=r"^\d{4}-\d{2}-\d{2}$"),
    end_date: Optional[str] = Query(None, pattern=r"^\d{4}-\d{2}-\d{2}$"),
    store_id: Optional[int] = None,
    product_id: Optional[int] = None,
    city_id: Optional[int] = None,
    category_id: Optional[int] = None,
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0),
):
    where, params = _filters(
        start_date, end_date, store_id, product_id, city_id, category_id
    )
    frame = query_dataframe(
        f"""
        SELECT product_id, first_category_id, COUNT(*) AS observations,
               COUNT(DISTINCT store_id) AS stores,
               SUM(sale_amount) AS normalized_sales_sum,
               AVG((stockout_hours > 0)::INT) * 100 AS stockout_day_pct,
               AVG((16.0 - stockout_hours) / 16.0) * 100 AS availability_pct
        FROM analytics.v_daily_sales v
        {where}
        GROUP BY product_id, first_category_id
        ORDER BY stockout_day_pct DESC, product_id
        """,
        params,
    )
    return _page(frame, limit, offset)


@app.get("/api/v1/sales/trends", response_model=PageResponse)
def sales_trends(
    start_date: Optional[str] = Query(None, pattern=r"^\d{4}-\d{2}-\d{2}$"),
    end_date: Optional[str] = Query(None, pattern=r"^\d{4}-\d{2}-\d{2}$"),
    store_id: Optional[int] = None,
    product_id: Optional[int] = None,
    city_id: Optional[int] = None,
    category_id: Optional[int] = None,
    limit: int = Query(180, ge=1, le=1000),
    offset: int = Query(0, ge=0),
):
    where, params = _filters(
        start_date, end_date, store_id, product_id, city_id, category_id
    )
    frame = query_dataframe(
        f"""
        SELECT date, COUNT(*) AS observations,
               SUM(sale_amount) AS normalized_sales_sum,
               AVG(sale_amount) AS avg_normalized_sales,
               AVG((stockout_hours > 0)::INT) * 100 AS stockout_day_pct,
               AVG((16.0 - stockout_hours) / 16.0) * 100 AS availability_pct
        FROM analytics.v_daily_sales v
        {where}
        GROUP BY date
        ORDER BY date
        """,
        params,
    )
    return _page(frame, limit, offset)


@app.get("/api/v1/inventory/risk", response_model=PageResponse)
def inventory_risk(
    start_date: Optional[str] = Query(None, pattern=r"^\d{4}-\d{2}-\d{2}$"),
    end_date: Optional[str] = Query(None, pattern=r"^\d{4}-\d{2}-\d{2}$"),
    store_id: Optional[int] = None,
    product_id: Optional[int] = None,
    city_id: Optional[int] = None,
    category_id: Optional[int] = None,
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0),
):
    where, params = _filters(
        start_date, end_date, store_id, product_id, city_id, category_id
    )
    frame = query_dataframe(
        f"""
        SELECT store_id, city_id, product_id, first_category_id,
               COUNT(*) AS observed_days,
               AVG((stockout_hours > 0)::INT) AS stockout_frequency,
               AVG(stockout_hours) AS avg_stockout_hours,
               AVG((16.0 - stockout_hours) / 16.0) AS availability_rate,
               AVG(sale_amount) AS avg_normalized_sales,
               MAX(date) AS last_observed_date
        FROM analytics.v_daily_sales v
        {where}
        GROUP BY store_id, city_id, product_id, first_category_id
        ORDER BY stockout_frequency DESC, avg_stockout_hours DESC
        """,
        params,
    )
    return _page(frame, limit, offset)


@app.get("/api/v1/forecasts", response_model=PageResponse)
def forecasts(
    start_date: Optional[str] = Query(None, pattern=r"^\d{4}-\d{2}-\d{2}$"),
    end_date: Optional[str] = Query(None, pattern=r"^\d{4}-\d{2}-\d{2}$"),
    horizon: Optional[int] = Query(None, ge=1, le=7),
    store_id: Optional[int] = None,
    product_id: Optional[int] = None,
    city_id: Optional[int] = None,
    category_id: Optional[int] = None,
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0),
):
    frame = _saved_csv("evaluation_predictions.csv.gz")
    if start_date and end_date and start_date > end_date:
        raise HTTPException(
            status_code=422, detail="start_date must be on or before end_date"
        )
    if start_date:
        frame = frame.loc[frame.date >= pd.Timestamp(start_date)]
    if end_date:
        frame = frame.loc[frame.date <= pd.Timestamp(end_date)]
    if horizon is not None:
        frame = frame.loc[frame.horizon == horizon]
    if store_id is not None:
        frame = frame.loc[frame.store_id == store_id]
    if product_id is not None:
        frame = frame.loc[frame.product_id == product_id]
    if city_id is not None or category_id is not None:
        pairs = _pair_ids(city_id, category_id, store_id, product_id)
        frame = frame.merge(pairs, on=KEYS, how="inner")
    return _page(frame, limit, offset)


@app.get("/api/v1/recommendations", response_model=PageResponse)
def recommendations(
    risk_level: Optional[str] = Query(None, pattern="^(low|medium|high)$"),
    horizon: Optional[int] = Query(None, ge=1, le=7),
    store_id: Optional[int] = None,
    product_id: Optional[int] = None,
    city_id: Optional[int] = None,
    category_id: Optional[int] = None,
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0),
):
    frame = _saved_csv("operational_recommendations.csv.gz")
    if risk_level:
        frame = frame.loc[frame.risk_category == risk_level]
    if horizon is not None:
        frame = frame.loc[frame.horizon == horizon]
    if store_id is not None:
        frame = frame.loc[frame.store_id == store_id]
    if product_id is not None:
        frame = frame.loc[frame.product_id == product_id]
    if city_id is not None or category_id is not None:
        pairs = _pair_ids(city_id, category_id, store_id, product_id)
        frame = frame.merge(pairs, on=KEYS, how="inner")
    return _page(frame, limit, offset)


@app.get("/api/v1/model/metrics")
def model_metrics():
    path = ARTIFACT_DIR / "metrics.json"
    if not path.is_file():
        raise HTTPException(
            status_code=503,
            detail="Model metrics are unavailable. Run forecasting first.",
        )
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        logger.exception("Saved model metrics are invalid JSON")
        raise HTTPException(
            status_code=503, detail="Saved model metrics are invalid"
        ) from error
