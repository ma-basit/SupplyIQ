"""Streamlit dashboard; all business data is retrieved through the HTTP API."""

import os
from datetime import date

import pandas as pd
import plotly.express as px
import requests
import streamlit as st

API_URL = os.getenv("SUPPLYIQ_API_URL", "http://127.0.0.1:8000").rstrip("/")
TRAINING_START = date(2023, 6, 5)
TRAINING_END = date(2025, 7, 13)


@st.cache_data(ttl=60)
def api_get(path, params=None):
    """Fetch a cached API result and raise clear errors for failed requests."""
    try:
        response = requests.get(
            f"{API_URL}{path}",
            params=params,
            timeout=(3, 20),
        )
        response.raise_for_status()
    except requests.RequestException as error:
        raise RuntimeError(
            f"SupplyIQ API request failed for {path}: {error}"
        ) from error
    return response.json()


def _optional_id(label, values, key):
    options = ["All"] + values
    selected = st.sidebar.selectbox(
        label, options, key=key,
        format_func=lambda value: "All" if value == "All" else f"{label} {value}",
    )
    return None if selected == "All" else selected


def _format_metric(value, suffix=""):
    if value is None:
        return "—"
    if isinstance(value, (int, float)):
        return f"{value:,.2f}{suffix}"
    return f"{value}{suffix}"


def _page_params(filters, limit=100):
    return {**filters, "limit": limit}


def _readable(frame):
    return frame.rename(columns=lambda name: name.replace("_", " ").capitalize())


def main():
    st.set_page_config(
        page_title="SupplyIQ | Retail Operations",
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.title("SupplyIQ | Retail operations intelligence")
    st.caption(
        "Normalized observed sales and recorded availability; this is decision "
        "support, not a true-demand or procurement system."
    )

    try:
        options = api_get("/api/v1/filters")
    except RuntimeError as error:
        st.error(str(error))
        st.info("Start the API with `uvicorn src.api:app --reload`.")
        st.stop()

    city = _optional_id(
        "City",
        [row["city_id"] for row in options["cities"]],
        "city_filter",
    )
    available_stores = [
        row["store_id"]
        for row in options["stores"]
        if city is None or row["city_id"] == city
    ]
    store = _optional_id("Store", available_stores, "store_filter")

    available_products = options["products"]
    category_options = sorted(
        {row["first_category_id"] for row in available_products}
    )
    category = _optional_id(
        "Product category", category_options, "category_filter"
    )
    product_options = [
        row["product_id"]
        for row in available_products
        if category is None or row["first_category_id"] == category
    ]
    product = _optional_id("Product", product_options, "product_filter")

    date_range = st.sidebar.date_input(
        "Historical date range",
        value=(TRAINING_START, TRAINING_END),
        min_value=TRAINING_START,
        max_value=TRAINING_END,
    )
    if not isinstance(date_range, tuple) or len(date_range) != 2:
        st.info("Choose both a start and end date.")
        st.stop()
    start_date, end_date = date_range
    if start_date > end_date:
        st.error("Start date must be on or before end date.")
        st.stop()

    filters = {
        "start_date": start_date.isoformat(),
        "end_date": end_date.isoformat(),
        "city_id": city,
        "store_id": store,
        "product_id": product,
        "category_id": category,
    }
    filters = {name: value for name, value in filters.items() if value is not None}
    page = st.sidebar.selectbox(
        "View",
        [
            "Executive overview",
            "Sales & availability",
            "Store & product performance",
            "Inventory risk",
            "Seven-day forecasts",
            "Operational recommendations",
            "Model performance & methodology",
        ],
    )

    try:
        if page == "Executive overview":
            kpis = api_get("/api/v1/kpis", filters)
            columns = st.columns(4)
            columns[0].metric("Observed records", f"{kpis['observations']:,}")
            columns[1].metric(
                "Normalized sales sum",
                _format_metric(kpis["normalized_sales_sum"]),
            )
            columns[2].metric(
                "Store-product days with stockout",
                _format_metric(kpis["stockout_day_pct"], "%"),
            )
            columns[3].metric(
                "Hour availability",
                _format_metric(kpis["availability_pct"], "%"),
            )
            st.caption(
                "Stockout-day frequency counts product-days with any stockout. "
                "Hour availability uses the 16 monitored hours per observation."
            )
            trends = api_get(
                "/api/v1/sales/trends",
                _page_params(filters, limit=1000),
            )["items"]
            if trends:
                frame = pd.DataFrame(trends)
                st.plotly_chart(
                    px.line(
                        frame,
                        x="date",
                        y="normalized_sales_sum",
                        title="Normalized observed sales over selected dates",
                        labels={
                            "date": "Date",
                            "normalized_sales_sum": "Normalized sales sum",
                        },
                    ),
                    use_container_width=True,
                )
        elif page == "Sales & availability":
            trends = api_get(
                "/api/v1/sales/trends",
                _page_params(filters, limit=1000),
            )["items"]
            frame = pd.DataFrame(trends)
            if frame.empty:
                st.info("No daily observations match the selected filters.")
            else:
                left, right = st.columns(2)
                left.plotly_chart(
                    px.line(
                        frame,
                        x="date",
                        y="avg_normalized_sales",
                        title="Average normalized observed sales",
                    ),
                    use_container_width=True,
                )
                right.plotly_chart(
                    px.line(
                        frame,
                        x="date",
                        y="availability_pct",
                        title="Monitored-hour availability",
                        range_y=[0, 100],
                    ),
                    use_container_width=True,
                )
                st.dataframe(_readable(frame), use_container_width=True, hide_index=True)
        elif page == "Store & product performance":
            for label, endpoint, identifier in (
                ("Stores", "stores", "store_id"),
                ("Products", "products", "product_id"),
            ):
                st.subheader(label)
                frame = pd.DataFrame(api_get(
                    f"/api/v1/{endpoint}", _page_params(filters, limit=100)
                )["items"])
                if frame.empty:
                    st.info("No matching records.")
                    continue
                top = frame.nlargest(10, "stockout_day_pct").copy()
                top["Identifier"] = top[identifier].astype(str)
                st.plotly_chart(px.bar(
                    top, x="stockout_day_pct", y="Identifier", orientation="h",
                    title=f"{label}: highest stockout frequency among returned records",
                    labels={"stockout_day_pct": "Stockout days (%)"},
                ), use_container_width=True)
                st.dataframe(_readable(frame), hide_index=True, use_container_width=True)
        elif page == "Inventory risk":
            data = api_get(
                "/api/v1/inventory/risk",
                _page_params(filters, limit=200),
            )["items"]
            frame = pd.DataFrame(data)
            if frame.empty:
                st.info("No inventory-risk rows match these filters.")
            else:
                top = frame.nlargest(15, "avg_stockout_hours").copy()
                top["Store / product"] = (top.store_id.astype(str) + " / " + top.product_id.astype(str))
                st.plotly_chart(px.bar(
                    top, x="avg_stockout_hours", y="Store / product", orientation="h",
                    title="Longest average stockouts among returned high-risk pairs",
                    labels={"avg_stockout_hours": "Average stockout hours"},
                ), use_container_width=True)
                st.caption("Showing up to 200 historical pairs, ranked by stockout frequency and duration.")
                st.dataframe(_readable(frame), use_container_width=True, hide_index=True)
        elif page == "Seven-day forecasts":
            horizon = st.selectbox("Forecast horizon day", list(range(1, 8)))
            params = {name: value for name, value in filters.items() if name not in {"start_date", "end_date"}}
            params.update({"horizon": horizon, "limit": 500})
            data = api_get("/api/v1/forecasts", params)["items"]
            st.info(
                "Forecasts cover the held-out 2025-07-14 to 2025-07-20 window. "
                "The historical date filter does not change this fixed evaluation window."
            )
            frame = pd.DataFrame(data)
            if frame.empty:
                st.info("No forecast rows match these filters.")
            else:
                st.plotly_chart(
                    px.histogram(
                        frame,
                        x="selected_prediction",
                        title="Predicted normalized observed sales (up to 500 returned rows)",
                        labels={"selected_prediction": "Predicted normalized sales"},
                        nbins=30,
                    ),
                    use_container_width=True,
                )
                st.dataframe(_readable(frame), use_container_width=True, hide_index=True)
        elif page == "Operational recommendations":
            risk_level = st.selectbox(
                "Priority", ["All", "high", "medium", "low"]
            )
            horizon = st.selectbox(
                "Forecast day", ["All", *list(range(1, 8))]
            )
            params = {
                name: value
                for name, value in filters.items()
                if name not in {"start_date", "end_date"}
            }
            if risk_level != "All":
                params["risk_level"] = risk_level
            if horizon != "All":
                params["horizon"] = horizon
            params["limit"] = 500
            data = api_get("/api/v1/recommendations", params)["items"]
            st.caption(
                "Categories are deterministic historical-risk heuristics, not "
                "probabilities or predictions of future stockouts."
            )
            frame = pd.DataFrame(data)
            if frame.empty:
                st.info("No recommendations match these filters.")
            else:
                st.caption("Showing up to 500 matching recommendations, not the full population.")
                counts = frame.risk_category.value_counts()
                for col, level in zip(st.columns(3), ["high", "medium", "low"]):
                    col.metric(f"{level.title()} priority (shown)", int(counts.get(level, 0)))
                fields = ["store_id", "product_id", "forecast_date", "horizon",
                          "risk_category", "predicted_sales", "suggested_action", "explanation"]
                st.dataframe(_readable(frame[fields]), use_container_width=True, hide_index=True)
        else:
            metrics = api_get("/api/v1/model/metrics")
            names = {"model_prediction": "Gradient boosting", "naive_prediction": "Naive",
                     "seasonal_naive_prediction": "Seasonal naive"}
            for key, heading in [("validation", "Chronological validation"),
                                 ("evaluation", "Final evaluation")]:
                st.subheader(heading)
                rows = []
                for method, result in metrics[key].items():
                    overall = result["overall"]
                    rows.append({"Method": names.get(method, method), "WAPE (%)": overall["wape_pct"],
                                 "MAE": overall["mae"], "RMSE": overall["rmse"],
                                 "Observations": overall["observations"]})
                frame = pd.DataFrame(rows)
                st.plotly_chart(px.bar(frame, x="Method", y="WAPE (%)", text_auto=".2f",
                                      title="Forecast error (lower is better)"), use_container_width=True)
                st.dataframe(frame, hide_index=True, use_container_width=True)
            with st.expander("Detailed technical metrics"):
                st.json(metrics)
            st.markdown(
                """
                **Interpretation:** observed normalized sales are forecast, not
                latent unconstrained demand. Model selection uses chronological validation. The final evaluation
                has been inspected during development and is not a new independent test. Recursive forecasts compound
                error and future realized weather, promotions, availability and
                sales are not model inputs. Aggregate WAPE can favor high-scale
                products, so product-level median WAPE is also reported.
                """
            )
    except (RuntimeError, KeyError, ValueError) as error:
        st.error(f"Unable to render this view: {error}")


if __name__ == "__main__":
    main()
