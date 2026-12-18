import pandas as pd
from fastapi.testclient import TestClient

from src import api

client = TestClient(api.app)


def test_health_uses_database_check(monkeypatch):
    monkeypatch.setattr(
        api,
        "query_dataframe",
        lambda query, params=None: pd.DataFrame(
            [{"database_connected": 1}]
        ),
    )
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "database": "connected"}


def test_kpi_filter_values_are_bound_parameters(monkeypatch):
    captured = {}

    def fake_query(query, params=None):
        captured["query"] = query
        captured["params"] = params
        return pd.DataFrame(
            [
                {
                    "observations": 1,
                    "stores": 1,
                    "products": 1,
                    "store_product_pairs": 1,
                    "normalized_sales_sum": 0.5,
                    "avg_normalized_sales": 0.5,
                    "stockout_day_pct": 0.0,
                    "unavailable_hour_pct": 0.0,
                    "availability_pct": 100.0,
                }
            ]
        )

    monkeypatch.setattr(api, "query_dataframe", fake_query)
    response = client.get(
        "/api/v1/kpis",
        params={
            "start_date": "2025-01-01",
            "end_date": "2025-01-31",
            "store_id": 7,
        },
    )
    assert response.status_code == 200
    assert "v.date >= %s" in captured["query"]
    assert "v.date <= %s" in captured["query"]
    assert captured["params"] == ("2025-01-01", "2025-01-31", 7)
    assert "2025-01-01" not in captured["query"]


def test_invalid_date_range_returns_422():
    response = client.get(
        "/api/v1/kpis",
        params={"start_date": "2025-02-01", "end_date": "2025-01-01"},
    )
    assert response.status_code == 422


def test_page_limit_is_bounded():
    response = client.get("/api/v1/stores", params={"limit": 501})
    assert response.status_code == 422


def test_missing_forecast_artifact_returns_explicit_503(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "ARTIFACT_DIR", tmp_path)
    response = client.get("/api/v1/forecasts")
    assert response.status_code == 503
    assert "Run the pipeline first" in response.json()["detail"]
