# SupplyIQ | Retail Operations Intelligence

**End-to-end data engineering, retail analytics, sales forecasting and operational decision support.**

SupplyIQ is a portfolio project that turns real historical retail data into an interactive analytics application. It helps operations teams understand sales and availability patterns, forecast seven-day observed sales, and prioritize store-product combinations for inventory review.

## Project highlights

| Metric | Result |
|---|---:|
| Retail observations processed | 7,939,549 |
| Stores / products | 1,057 / 576 |
| Historical observations with stockouts | 48.20% |
| Monitored-hour availability | 77.84% |
| Seven-day evaluation WAPE | 29.37% |
| Error reduction vs seasonal naive | 19.6% |
| Automated tests passed | 18 |

## Architecture

```mermaid
flowchart TD
    A[Hugging Face dataset] --> B[Raw Parquet]
    B --> C[DuckDB validation and transformation]
    C --> D[Processed Parquet]
    D --> E[(PostgreSQL warehouse)]
    E --> F[SQL analytics and KPIs]
    E --> G[Scikit-learn forecasting]
    G --> H[Saved forecasts and metrics]
    E --> I[Rule-based decision support]
    H --> I
    F --> J[FastAPI]
    H --> J
    I --> J
    J --> K[Streamlit and Plotly dashboard]
```

PostgreSQL, FastAPI and Streamlit run as separate services managed by Docker Compose.

## Data source

[FreshRetailNet-LT](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-LT), published by Dingdong-Inc under CC BY 4.0, contains anonymized store and product identifiers, daily and hourly sales, stock availability, promotions, calendar and weather information.

| Split | Observations | Period |
|---|---:|---|
| Historical training data | 7,869,549 | 2023-06-05 to 2025-07-13 |
| Final evaluation | 70,000 | 2025-07-14 to 2025-07-20 |

Sales values are normalized observed sales, not physical quantities, revenue or unconstrained demand. The original dataset is not included in this repository.

## Data engineering

- Automated dataset acquisition using Hugging Face Hub.
- Schema, missing-value, duplicate, business-rule and hourly-to-daily reconciliation checks.
- SQL transformations in DuckDB and compressed Parquet storage using PyArrow.
- Transactional bulk loading into PostgreSQL with source-to-target reconciliation.
- Watermark-based incremental historical replay with duplicate prevention.
- Stage-level logging, error handling and execution-time monitoring.

The analytical warehouse uses a fact constellation with three dimensions (`dim_store`, `dim_product`, `dim_date`) and two fact tables (`fact_daily_sales`, `fact_daily_weather`). Primary keys, foreign keys and business constraints enforce data integrity. Separating weather observations reduces repeated data at the store-date grain.

A local full pipeline run with cached source files took approximately 53 seconds. Processed Parquet files occupied approximately 22.5 MB. These measurements are hardware- and workload-dependent.

## Business analytics

SQL views and Python analysis support sales trends, availability, store and product comparisons, promotion associations and historical stockout patterns.

Selected findings from historical data:

- 48.20% of observed store-product-days experienced at least one stockout.
- 22.16% of monitored hours were unavailable.
- Among 406 products with sufficient available observations in both promotion groups, the median within-product observed-sales difference was 27.96%. This is an association, not a causal estimate.

## Machine learning: seven-day sales forecasting

The forecasting pipeline uses scikit-learn's `HistGradientBoostingRegressor`, trained on a fixed sample of up to 300,000 historical feature rows. Features include calendar-based sales lags, rolling statistics over previous observations, store and product attributes, historical availability, promotions and weather.

- Chronological validation: July 7–13, 2025.
- Final evaluation: July 14–20, 2025.
- Recursive forecasting uses earlier predictions to generate subsequent days.
- Missing historical dates are not treated as zero sales.
- Future realized sales, weather, promotions and stockout outcomes are excluded from predictors.
- Model selection is based on validation WAPE, with naive and seasonal-naive reference methods.

### Forecasting results

| Method | Validation WAPE | Final evaluation WAPE |
|---|---:|---:|
| Naive | 47.61% | 42.58% |
| Seasonal naive | 38.87% | 36.54% |
| Histogram gradient boosting | **31.26%** | **29.37%** |

On 70,000 evaluation observations, the model achieved MAE of 0.5362 and RMSE of 0.8116 in normalized sales units. WAPE measures total absolute error relative to total actual sales; lower is better. The model reduced WAPE by approximately 31.0% relative to naive and 19.6% relative to seasonal naive. The evaluation period was reused to verify a feature-engineering correction; it is not a new independent test set.

## Operational decision support

Historical stockout indicators and forecast-based pressure rules generate suggested actions for operations teams, such as checking shelf availability, inventory records and replenishment execution.

| Priority | Store-product-day recommendations |
|---|---:|
| High | 48,706 |
| Medium | 20,769 |
| Low | 525 |

These categories are deterministic heuristics, not calibrated stockout probabilities or purchase orders. The high-priority share of 69.58% indicates limited selectivity.

## Interactive dashboard

| View | Purpose |
|---|---|
| Executive overview | Overall sales and availability KPIs and historical trends |
| Sales & availability | Explore sales patterns and monitored-hour availability |
| Store & product performance | Compare performance and identify recurring availability issues |
| Inventory risk | Identify historically stockout-prone store-product combinations |
| Seven-day forecasts | Explore predicted observed sales by forecast horizon |
| Operational recommendations | Filter suggested actions by priority and forecast day |
| Model performance & methodology | Compare forecasting errors and understand evaluation methods |

The dashboard supports city, store, product category, product and historical date filters, interactive Plotly charts and chart image export. Identifiers remain anonymized. Forecasts cover the fixed historical evaluation week; recommendation tables and their displayed counts are bounded subsets.

### Dashboard screenshots

#### Executive overview

![Executive overview with retail KPIs and historical sales trends](screenshots/executive-overview.png)

#### Sales and availability

![Historical sales and monitored-hour availability](screenshots/sales-availability.png)

#### Operational recommendations

![Filtered operational recommendations and suggested actions](screenshots/operational-recommendations.png)

The priority cards count only the displayed subset of up to 500 recommendations, not the entire evaluation population.

#### Model performance and methodology

![Chronological validation comparison](screenshots/model-validation.png)

![Final evaluation comparison and methodology notes](screenshots/model-evaluation.png)

## API and application

FastAPI exposes ten read-only routes for health, filters, KPIs, store/product performance, sales trends, inventory risk, forecasts, recommendations and model metrics. Streamlit requests these results as JSON and renders the user interface. The API reads historical analytics from PostgreSQL and forecast results from generated artifacts.

## Technology stack

| Area | Tools |
|---|---|
| Data acquisition | Hugging Face Hub |
| Data engineering | Python, DuckDB, PyArrow, Parquet |
| Warehouse and analytics | PostgreSQL, SQL, Pandas, NumPy |
| Machine learning | Scikit-learn |
| Application | FastAPI, Uvicorn, Streamlit, Plotly |
| Testing and infrastructure | pytest, Ruff, Docker, Docker Compose |
| Exploration and development | Jupyter, VS Code, Git, GitHub Copilot |

## Repository structure

```text
src/          Pipeline, analytics, forecasting, decision support, API, dashboard
sql/          Warehouse schema and analytical views
notebooks/    Data profiling and business analytics
tests/       Automated tests
Dockerfile    Application image
compose.yaml  PostgreSQL, API and dashboard services
run_pipeline.py  ETL entry point
```

## Local application

With the local warehouse, environment configuration and generated forecast artifacts already prepared:

```bash
docker compose up -d --build
```

- Dashboard: http://127.0.0.1:8501
- API documentation: http://127.0.0.1:8000/docs

The application image build, local service startup and dashboard were verified. The final automated test run passed all 18 tests. Raw data, generated artifacts, credentials and local environments are excluded from version control. This repository documents the portfolio implementation; a complete independent setup from a fresh clone has not been verified.

## Scope and limitations

- Historical data replay, not live retail ingestion.
- Observed-sales forecasts are affected by stockouts and do not estimate unconstrained demand.
- No on-hand inventory quantities, supplier lead times or procurement costs for exact order optimization.
- Risk rules provide review priorities rather than automated inventory decisions.
- Local deployment only; no public hosting or verified CI workflow.

Developed as an independent portfolio project using AI-assisted coding for implementation and debugging, with local execution, testing and review.
