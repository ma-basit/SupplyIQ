"""Chronological seven-day observed-sales forecasting and evaluation."""

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
EVAL_FILE = BASE_DIR / "data" / "raw" / "data" / "eval.parquet"


TRAINING_HISTORY_START = pd.Timestamp("2024-12-01")
MODEL_TRAINING_START = pd.Timestamp("2025-02-01")
VALIDATION_START = pd.Timestamp("2025-07-07")
VALIDATION_END = pd.Timestamp("2025-07-13")
EVALUATION_START = pd.Timestamp("2025-07-14")
EVALUATION_END = pd.Timestamp("2025-07-20")
MAX_TRAINING_ROWS = 300_000
RANDOM_STATE = 31
ARTIFACT_DIR = BASE_DIR / "artifacts" / "forecast"
KEYS = ["store_id", "product_id"]
FEATURE_COLUMNS = [
    "store_id",
    "product_id",
    "city_id",
    "management_group_id",
    "first_category_id",
    "second_category_id",
    "third_category_id",
    "weekday",
    "month",
    "day_of_year",
    "holiday_flag",
    "lag_1",
    "lag_7",
    "lag_14",
    "lag_28",
    "recent_mean_7obs",
    "recent_std_7obs",
    "recent_sales_count_7obs",
    "days_since_last_obs",
    "lag_1_stockout_hours",
    "recent_stockout_rate_7obs",
    "lag_1_discount",
    "recent_discount_7obs",
    "lag_1_activity_flag",
    "lag_1_temperature",
    "lag_1_precipitation",
]
FEATURE_DEFINITIONS = {
    "lag_1": "Observed sale_amount on the immediately preceding calendar day, otherwise missing.",
    "lag_7": "Observed sale_amount exactly seven calendar days earlier, otherwise missing.",
    "lag_14": "Observed sale_amount exactly fourteen calendar days earlier, otherwise missing.",
    "lag_28": "Observed sale_amount exactly twenty-eight calendar days earlier, otherwise missing.",
    "recent_mean_7obs": "Mean of up to seven previous observed records for this store-product pair; absent dates are not filled with zero.",
    "recent_std_7obs": "Sample standard deviation over the same preceding observed records.",
    "recent_sales_count_7obs": "Number of preceding observed records used for the rolling sales features.",
    "days_since_last_obs": "Calendar-day gap between the target day and the last known observation.",
    "lag_1_stockout_hours": "Stockout hours recorded on the immediately preceding calendar day.",
    "recent_stockout_rate_7obs": "Mean stockout-hour fraction among the preceding up to seven records with known stockout hours.",
    "lag_1_discount": "Historical discount from the immediately preceding calendar day; no future promotion value is used.",
    "recent_discount_7obs": "Mean known discount across the preceding up to seven observations.",
    "lag_1_activity_flag": "Historical activity flag from the immediately preceding calendar day.",
    "lag_1_temperature": "Historical temperature from the immediately preceding calendar day.",
    "lag_1_precipitation": "Historical precipitation from the immediately preceding calendar day.",
    "weekday": "ISO weekday known for the forecast target date.",
    "month": "Calendar month known for the forecast target date.",
    "day_of_year": "Calendar day-of-year known for the forecast target date.",
    "holiday_flag": (
        "Date-dimension holiday indicator assumed published and known when "
        "the forecast is issued."
    ),
    "store_id": "Encoded store identifier.",
    "product_id": "Encoded product identifier.",
    "city_id": "Static store city identifier.",
    "management_group_id": "Static product management-group identifier.",
    "first_category_id": "Static product first-level category identifier.",
    "second_category_id": "Static product second-level category identifier.",
    "third_category_id": "Static product third-level category identifier.",
}


def _rolling_group_feature(frame, column, operation):
    grouped = frame.groupby(KEYS, sort=False)[column]
    return grouped.transform(
        lambda values: getattr(
            values.shift(1).rolling(window=7, min_periods=1), operation
        )()
    )


def engineer_features(data):
    """Create lagged features without filling missing dates or using future rows."""
    required = {
        *KEYS,
        "date",
        "sale_amount",
        "stockout_hours",
        "discount",
        "activity_flag",
        "holiday_flag",
        "city_id",
        "management_group_id",
        "first_category_id",
        "second_category_id",
        "third_category_id",
        "avg_temperature",
        "precipitation",
    }
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Missing forecasting input columns: {sorted(missing)}")

    frame = data.sort_values(KEYS + ["date"]).copy()
    frame["date"] = pd.to_datetime(frame["date"])
    grouped = frame.groupby(KEYS, sort=False)
    frame["weekday"] = frame["date"].dt.day_of_week + 1
    frame["month"] = frame["date"].dt.month
    frame["day_of_year"] = frame["date"].dt.day_of_year

    previous_date = grouped["date"].shift(1)
    frame["days_since_last_obs"] = (
        frame["date"] - previous_date
    ).dt.days.astype(float)
    # Match calendar dates, not row positions, without filling absent dates.
    sales_by_date = frame.set_index(KEYS + ["date"])["sale_amount"]
    for lag in (1, 7, 14, 28):
        lookup = pd.MultiIndex.from_arrays(
            [frame[key] for key in KEYS]
            + [frame["date"] - pd.Timedelta(days=lag)],
            names=KEYS + ["date"],
        )
        frame[f"lag_{lag}"] = sales_by_date.reindex(lookup).to_numpy()

    frame["recent_mean_7obs"] = _rolling_group_feature(
        frame, "sale_amount", "mean"
    )
    frame["recent_std_7obs"] = _rolling_group_feature(
        frame, "sale_amount", "std"
    )
    frame["recent_sales_count_7obs"] = grouped["sale_amount"].transform(
        lambda values: values.shift(1).rolling(7, min_periods=1).count()
    )

    prior_stockout = grouped["stockout_hours"].shift(1)
    frame["lag_1_stockout_hours"] = prior_stockout.where(
        frame["days_since_last_obs"].eq(1)
    )
    frame["recent_stockout_rate_7obs"] = (
        frame.groupby(KEYS, sort=False)["stockout_hours"].transform(
            lambda values: (
                values.shift(1).div(16).rolling(7, min_periods=1).mean()
            )
        )
    )
    prior_discount = grouped["discount"].shift(1)
    frame["lag_1_discount"] = prior_discount.where(
        frame["days_since_last_obs"].eq(1)
    )
    frame["recent_discount_7obs"] = _rolling_group_feature(
        frame, "discount", "mean"
    )
    prior_activity = grouped["activity_flag"].shift(1)
    frame["lag_1_activity_flag"] = prior_activity.where(
        frame["days_since_last_obs"].eq(1)
    )
    for source, target in (
        ("avg_temperature", "lag_1_temperature"),
        ("precipitation", "lag_1_precipitation"),
    ):
        frame[target] = grouped[source].shift(1).where(
            frame["days_since_last_obs"].eq(1)
        )
    return frame


def calculate_metrics(actual, predicted):
    """Return scale-aware forecast errors without hiding zero-denominator WAPE."""
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    valid = np.isfinite(actual) & np.isfinite(predicted)
    actual, predicted = actual[valid], predicted[valid]
    if not len(actual):
        return {
            "observations": 0,
            "mae": None,
            "rmse": None,
            "wape_pct": None,
            "bias_pct": None,
        }
    denominator = np.abs(actual).sum()
    return {
        "observations": len(actual),
        "mae": float(np.mean(np.abs(predicted - actual))),
        "rmse": float(np.sqrt(np.mean(np.square(predicted - actual)))),
        "wape_pct": (
            float(np.abs(predicted - actual).sum() / denominator * 100)
            if denominator
            else None
        ),
        "bias_pct": (
            float((predicted - actual).sum() / denominator * 100)
            if denominator
            else None
        ),
    }


def load_training_history(start_date=TRAINING_HISTORY_START):
    """Read only historical model fields from the PostgreSQL warehouse."""
    from src.analytics import query_dataframe

    return query_dataframe(
        """
        SELECT s.store_id, s.product_id, st.city_id,
               p.management_group_id, p.first_category_id,
               p.second_category_id, p.third_category_id,
               s.date, s.sale_amount, s.stockout_hours, s.discount,
               s.activity_flag, d.holiday_flag,
               w.avg_temperature, w.precipitation
        FROM warehouse.fact_daily_sales s
        JOIN warehouse.dim_store st USING (store_id)
        JOIN warehouse.dim_product p USING (product_id)
        JOIN warehouse.dim_date d USING (date)
        LEFT JOIN warehouse.fact_daily_weather w
          ON w.store_id = s.store_id AND w.date = s.date
        WHERE s.date >= %s AND s.date <= %s
        ORDER BY s.store_id, s.product_id, s.date
        """,
        (start_date.date(), VALIDATION_END.date()),
    )


def load_training_history_from_parquet(start_date=TRAINING_HISTORY_START):
    """Load source training rows for an explicit offline/reproducibility run."""
    columns = [
        "store_id",
        "product_id",
        "city_id",
        "management_group_id",
        "first_category_id",
        "second_category_id",
        "third_category_id",
        "dt",
        "sale_amount",
        "stock_hour6_22_cnt",
        "discount",
        "activity_flag",
        "holiday_flag",
        "avg_temperature",
        "precpt",
    ]
    frame = pd.read_parquet(
        BASE_DIR / "data" / "raw" / "data" / "train.parquet",
        columns=columns,
        filters=[
            ("dt", ">=", start_date.strftime("%Y-%m-%d")),
            ("dt", "<=", VALIDATION_END.strftime("%Y-%m-%d")),
        ],
    )
    return frame.rename(
        columns={
            "dt": "date",
            "stock_hour6_22_cnt": "stockout_hours",
            "precpt": "precipitation",
        }
    )


def load_future_calendar(start_date, end_date):
    """Read known calendar attributes only; no future sales/weather are queried."""
    from src.analytics import query_dataframe

    calendar = query_dataframe(
        """
        SELECT date, holiday_flag
        FROM warehouse.dim_date
        WHERE date BETWEEN %s AND %s
        ORDER BY date
        """,
        (start_date.date(), end_date.date()),
    )
    calendar["date"] = pd.to_datetime(calendar["date"])
    expected = pd.date_range(start_date, end_date, freq="D")
    if not calendar["date"].tolist() == list(expected):
        raise ValueError("Warehouse date dimension does not cover forecast dates")
    return calendar


def load_future_calendar_from_parquet(history, start_date, end_date):
    """Use only the known holiday flag for target dates from source files."""
    if end_date <= VALIDATION_END:
        calendar = history.loc[
            history["date"].between(start_date, end_date),
            ["date", "holiday_flag"],
        ].drop_duplicates()
    else:
        calendar = pd.read_parquet(
            EVAL_FILE, columns=["dt", "holiday_flag"]
        ).rename(columns={"dt": "date"})
        calendar["date"] = pd.to_datetime(calendar["date"])
        calendar = calendar.loc[
            calendar["date"].between(start_date, end_date)
        ].drop_duplicates()
    calendar = calendar.sort_values("date").reset_index(drop=True)
    if calendar["date"].duplicated().any():
        raise ValueError("Conflicting holiday flags for a forecast date")
    expected = pd.date_range(start_date, end_date, freq="D")
    if calendar["date"].tolist() != list(expected):
        raise ValueError("Source data does not cover the forecast calendar")
    return calendar


def load_evaluation_schedule():
    """Read evaluation pair/date identifiers only, never labels or future covariates."""
    schedule = pd.read_parquet(
        EVAL_FILE, columns=["store_id", "product_id", "dt"]
    ).rename(columns={"dt": "date"})
    schedule["date"] = pd.to_datetime(schedule["date"])
    if schedule.duplicated(KEYS + ["date"]).any():
        raise ValueError("Evaluation schedule contains duplicate pair/date keys")
    dates = sorted(schedule["date"].unique())
    if len(dates) != 7 or dates[0] != EVALUATION_START or dates[-1] != EVALUATION_END:
        raise ValueError("Expected the untouched seven-day evaluation schedule")
    counts = schedule.groupby(KEYS)["date"].nunique()
    if not counts.eq(7).all():
        raise ValueError("Evaluation schedule must contain seven dates per pair")
    return schedule


def build_regressor():
    """Build the fixed, CPU-conscious histogram gradient-boosting model."""
    from sklearn.ensemble import HistGradientBoostingRegressor

    return HistGradientBoostingRegressor(
        learning_rate=0.08,
        max_iter=100,
        max_leaf_nodes=31,
        min_samples_leaf=40,
        l2_regularization=1.0,
        early_stopping=False,
        random_state=RANDOM_STATE,
    )


def _fit_model(feature_frame, cutoff):
    training = feature_frame.loc[
        feature_frame["date"].between(MODEL_TRAINING_START, cutoff)
    ]
    if len(training) < 100:
        raise ValueError("Insufficient chronological training observations")
    if len(training) > MAX_TRAINING_ROWS:
        training = training.sample(
            MAX_TRAINING_ROWS, random_state=RANDOM_STATE
        )
    X = training[FEATURE_COLUMNS].astype("float32")
    y = training["sale_amount"].astype("float32")
    model = build_regressor()
    model.fit(X, y)
    return model, len(training)


def _optional_float(value):
    if value is None or pd.isna(value):
        return np.nan
    return float(value)


def _features_from_history(records, target_date, holiday_flag):
    if not records:
        raise ValueError("Cannot forecast a pair without historical observations")
    history = sorted(records, key=lambda row: row["date"])
    last = history[-1]
    target_date = pd.Timestamp(target_date)
    by_date = {pd.Timestamp(row["date"]): row for row in history}

    def exact(lag, column):
        row = by_date.get(target_date - pd.Timedelta(days=lag))
        return _optional_float(row.get(column)) if row else np.nan

    recent = history[-7:]
    sales = np.array(
        [_optional_float(row.get("sale_amount")) for row in recent], dtype=float
    )
    sales = sales[np.isfinite(sales)]
    stockouts = np.array(
        [
            _optional_float(row.get("stockout_hours"))
            for row in recent
        ],
        dtype=float,
    )
    stockouts = stockouts[np.isfinite(stockouts)]
    discounts = np.array(
        [_optional_float(row.get("discount")) for row in recent], dtype=float
    )
    discounts = discounts[np.isfinite(discounts)]
    last_observed_date = pd.Timestamp(last["date"])
    return {
        "store_id": last["store_id"],
        "product_id": last["product_id"],
        "city_id": last["city_id"],
        "management_group_id": last["management_group_id"],
        "first_category_id": last["first_category_id"],
        "second_category_id": last["second_category_id"],
        "third_category_id": last["third_category_id"],
        "weekday": target_date.weekday() + 1,
        "month": target_date.month,
        "day_of_year": target_date.day_of_year,
        "holiday_flag": int(bool(holiday_flag)),
        "lag_1": exact(1, "sale_amount"),
        "lag_7": exact(7, "sale_amount"),
        "lag_14": exact(14, "sale_amount"),
        "lag_28": exact(28, "sale_amount"),
        "recent_mean_7obs": float(sales.mean()) if len(sales) else np.nan,
        "recent_std_7obs": float(sales.std(ddof=1)) if len(sales) > 1 else np.nan,
        "recent_sales_count_7obs": float(len(sales)),
        "days_since_last_obs": float((target_date - last_observed_date).days),
        "lag_1_stockout_hours": exact(1, "stockout_hours"),
        "recent_stockout_rate_7obs": (
            float(stockouts.mean() / 16) if len(stockouts) else np.nan
        ),
        "lag_1_discount": exact(1, "discount"),
        "recent_discount_7obs": (
            float(discounts.mean()) if len(discounts) else np.nan
        ),
        "lag_1_activity_flag": exact(1, "activity_flag"),
        "lag_1_temperature": exact(1, "avg_temperature"),
        "lag_1_precipitation": exact(1, "precipitation"),
    }


def _baseline_predictions(records, target_date):
    """Calculate persistence baselines from their own recursively updated history."""
    target_date = pd.Timestamp(target_date)
    by_date = {pd.Timestamp(row["date"]): row for row in records}

    def exact(lag):
        row = by_date.get(target_date - pd.Timedelta(days=lag))
        return _optional_float(row.get("sale_amount")) if row else np.nan

    lag_1 = exact(1)
    lag_7 = exact(7)
    recent_sales = [
        _optional_float(row.get("sale_amount")) for row in records[-7:]
    ]
    recent_sales = [value for value in recent_sales if np.isfinite(value)]
    last_observed = recent_sales[-1] if recent_sales else 0.0
    naive = lag_1 if np.isfinite(lag_1) else last_observed
    seasonal_naive = lag_7
    if not np.isfinite(seasonal_naive):
        seasonal_naive = lag_1 if np.isfinite(lag_1) else last_observed
    return max(0.0, float(naive)), max(0.0, float(seasonal_naive))


def recursive_forecast(history, pairs, calendar, model):
    """Forecast each pair recursively; future realized covariates are never used."""
    cutoff = calendar["date"].min() - pd.Timedelta(days=1)
    past = history.loc[history["date"] <= cutoff].copy()
    if past.empty:
        raise ValueError("No historical data precedes the forecast horizon")
    recent = past.sort_values(KEYS + ["date"]).groupby(KEYS, sort=False)
    pair_records = {
        "model": {},
        "naive": {},
        "seasonal_naive": {},
    }
    for key, frame in recent:
        records = frame.tail(35).to_dict(orient="records")
        for method, method_records in pair_records.items():
            method_records[key] = [
                record.copy() for record in records
            ]

    pair_keys = [tuple(row) for row in pairs[KEYS].drop_duplicates().itertuples(index=False, name=None)]
    missing_pairs = set(pair_keys).difference(pair_records["model"])
    if missing_pairs:
        raise ValueError(f"No historical sales for {len(missing_pairs)} forecast pairs")

    holiday_lookup = dict(zip(calendar["date"], calendar["holiday_flag"]))
    predictions = []
    feature_rows = []
    for target_date in calendar["date"]:
        rows = []
        keys_this_day = []
        baseline_values = []
        for key in pair_keys:
            row = _features_from_history(
                pair_records["model"][key],
                target_date,
                holiday_lookup[target_date],
            )
            feature_rows.append(
                {
                    "store_id": key[0],
                    "product_id": key[1],
                    "date": target_date,
                    **{name: row[name] for name in FEATURE_COLUMNS},
                }
            )
            rows.append(row)
            keys_this_day.append(key)
            naive = _baseline_predictions(
                pair_records["naive"][key], target_date
            )[0]
            seasonal_naive = _baseline_predictions(
                pair_records["seasonal_naive"][key], target_date
            )[1]
            baseline_values.append((naive, seasonal_naive))
        X = pd.DataFrame(
            [{name: row[name] for name in FEATURE_COLUMNS} for row in rows],
            columns=FEATURE_COLUMNS,
        ).astype("float32")
        model_prediction = np.maximum(0.0, model.predict(X))
        for key, row, predicted, (naive, seasonal) in zip(
            keys_this_day, rows, model_prediction, baseline_values
        ):
            predictions.append(
                {
                    "store_id": key[0],
                    "product_id": key[1],
                    "date": target_date,
                    "horizon": int((target_date - calendar["date"].min()).days + 1),
                    "model_prediction": float(predicted),
                    "naive_prediction": naive,
                    "seasonal_naive_prediction": seasonal,
                }
            )
            for method, value in (
                ("model", predicted),
                ("naive", naive),
                ("seasonal_naive", seasonal),
            ):
                pair_records[method][key].append(
                    {
                        "store_id": key[0],
                        "product_id": key[1],
                        "date": target_date,
                        "sale_amount": float(value),
                        "stockout_hours": np.nan,
                        "discount": np.nan,
                        "activity_flag": np.nan,
                        "avg_temperature": np.nan,
                        "precipitation": np.nan,
                        "city_id": row["city_id"],
                        "management_group_id": row["management_group_id"],
                        "first_category_id": row["first_category_id"],
                        "second_category_id": row["second_category_id"],
                        "third_category_id": row["third_category_id"],
                    }
                )
    return pd.DataFrame(predictions), pd.DataFrame(feature_rows)


def _score_predictions(predictions, actuals):
    merged = predictions.merge(actuals, on=KEYS + ["date"], how="inner")
    if merged.empty:
        raise ValueError("Forecast predictions do not match any actual observations")
    results = {}
    for method in (
        "model_prediction",
        "naive_prediction",
        "seasonal_naive_prediction",
    ):
        overall = calculate_metrics(merged["sale_amount"], merged[method])
        by_horizon = {
            str(int(horizon)): calculate_metrics(group["sale_amount"], group[method])
            for horizon, group in merged.groupby("horizon")
        }
        series_metrics = merged.groupby(KEYS).apply(
            lambda group, method=method: calculate_metrics(
                group["sale_amount"], group[method]
            )["wape_pct"],
            include_groups=False,
        ).dropna()
        overall["median_store_product_wape_pct"] = (
            float(series_metrics.median()) if len(series_metrics) else None
        )
        results[method] = {"overall": overall, "by_horizon": by_horizon}
    return results, merged


def _jsonable(value):
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (np.integer, np.floating)):
        value = value.item()
    if hasattr(value, "isoformat"):
        return value.isoformat()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _save_json(path, payload):
    Path(path).write_text(
        json.dumps(_jsonable(payload), indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def run_forecasting(source="postgres"):
    """Train, validate, refit, evaluate and persist the seven-day system."""
    if source == "postgres":
        history = load_training_history()
    elif source == "parquet":
        history = load_training_history_from_parquet()
    else:
        raise ValueError("source must be either 'postgres' or 'parquet'")
    history["date"] = pd.to_datetime(history["date"])
    if history["date"].max() != VALIDATION_END:
        raise ValueError("Training warehouse does not end on the expected date")
    features = engineer_features(history)

    validation_model, validation_rows = _fit_model(
        features, VALIDATION_START - pd.Timedelta(days=1)
    )
    if source == "postgres":
        validation_calendar = load_future_calendar(
            VALIDATION_START, VALIDATION_END
        )
    else:
        validation_calendar = load_future_calendar_from_parquet(
            history, VALIDATION_START, VALIDATION_END
        )
    validation_pairs = history.loc[
        history["date"] < VALIDATION_START, KEYS
    ].drop_duplicates()
    validation_predictions, validation_features = recursive_forecast(
        history,
        validation_pairs,
        validation_calendar,
        validation_model,
    )
    validation_actuals = history.loc[
        history["date"].between(VALIDATION_START, VALIDATION_END),
        KEYS + ["date", "sale_amount"],
    ]
    validation_metrics, validation_scored = _score_predictions(
        validation_predictions, validation_actuals
    )
    method_map = {
        "model_prediction": "hist_gradient_boosting",
        "naive_prediction": "naive",
        "seasonal_naive_prediction": "seasonal_naive",
    }
    selected_column = min(
        validation_metrics,
        key=lambda name: (
            validation_metrics[name]["overall"]["wape_pct"]
            if validation_metrics[name]["overall"]["wape_pct"] is not None
            else float("inf")
        ),
    )
    selected_method = method_map[selected_column]

    final_model, final_training_rows = _fit_model(features, VALIDATION_END)
    evaluation_schedule = load_evaluation_schedule()
    if source == "postgres":
        final_calendar = load_future_calendar(
            EVALUATION_START, EVALUATION_END
        )
    else:
        final_calendar = load_future_calendar_from_parquet(
            history, EVALUATION_START, EVALUATION_END
        )
    evaluation_pairs = evaluation_schedule[KEYS].drop_duplicates()
    evaluation_predictions, _ = recursive_forecast(
        history, evaluation_pairs, final_calendar, final_model
    )
    evaluation_predictions["selected_prediction"] = evaluation_predictions[
        selected_column
    ]
    evaluation_predictions["selected_method"] = selected_method

    # Evaluation labels are opened only after all seven days have been forecast.
    evaluation_actuals = pd.read_parquet(
        EVAL_FILE, columns=["store_id", "product_id", "dt", "sale_amount"]
    ).rename(columns={"dt": "date"})
    evaluation_actuals["date"] = pd.to_datetime(evaluation_actuals["date"])
    evaluation_metrics, _evaluation_scored = _score_predictions(
        evaluation_predictions, evaluation_actuals
    )

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    import joblib

    joblib.dump(final_model, ARTIFACT_DIR / "supplyiq_hist_gradient_boosting.joblib")
    evaluation_predictions.to_csv(
        ARTIFACT_DIR / "evaluation_predictions.csv.gz",
        index=False,
        compression="gzip",
    )
    validation_predictions.to_csv(
        ARTIFACT_DIR / "validation_predictions.csv.gz",
        index=False,
        compression="gzip",
    )
    _save_json(
        ARTIFACT_DIR / "metrics.json",
        {
            "validation": validation_metrics,
            "evaluation": evaluation_metrics,
        },
    )
    _save_json(
        ARTIFACT_DIR / "feature_definitions.json", FEATURE_DEFINITIONS
    )
    metadata = {
        "model": "sklearn.ensemble.HistGradientBoostingRegressor",
        "training_period": {
            "feature_history_start": TRAINING_HISTORY_START.date(),
            "validation_fit_end": (VALIDATION_START - pd.Timedelta(days=1)).date(),
            "final_fit_end": VALIDATION_END.date(),
        },
        "validation_period": [VALIDATION_START.date(), VALIDATION_END.date()],
        "evaluation_period": [EVALUATION_START.date(), EVALUATION_END.date()],
        "validation_sample_rows": validation_rows,
        "final_training_sample_rows": final_training_rows,
        "selected_method_by_validation_wape": selected_method,
        "history_source": source,
        "feature_columns": FEATURE_COLUMNS,
        "max_training_rows": MAX_TRAINING_ROWS,
        "seed": RANDOM_STATE,
        "limitations": [
            "Targets are normalized observed sales, not true unconstrained demand.",
            "Stockouts censor observed sales.",
            "Future realized promotions, weather, sales and stockout outcomes are not predictors.",
            "Missing store-product dates are not imputed as zero.",
            "The seven-step recursive forecasts compound model error.",
        ],
    }
    _save_json(ARTIFACT_DIR / "model_metadata.json", metadata)

    importance = {}
    if not validation_scored.empty:
        from sklearn.inspection import permutation_importance

        scored_for_importance = (
            validation_predictions.merge(
                validation_actuals, on=KEYS + ["date"], how="inner"
            )
            .merge(validation_features, on=KEYS + ["date"], how="inner")
        )
        sample_count = min(1500, len(scored_for_importance))
        sample_idx = np.linspace(
            0, len(scored_for_importance) - 1, sample_count, dtype=int
        )
        sample = scored_for_importance.iloc[sample_idx]
        result = permutation_importance(
            validation_model,
            sample[FEATURE_COLUMNS],
            sample["sale_amount"],
            n_repeats=2,
            random_state=RANDOM_STATE,
            scoring="neg_mean_absolute_error",
        )
        importance = dict(
            sorted(
                zip(FEATURE_COLUMNS, result.importances_mean),
                key=lambda item: item[1],
                reverse=True,
            )
        )
    _save_json(ARTIFACT_DIR / "feature_importance.json", importance)

    return {
        "validation": validation_metrics,
        "evaluation": evaluation_metrics,
        "selected_method": selected_method,
        "prediction_path": str(ARTIFACT_DIR / "evaluation_predictions.csv.gz"),
        "artifact_dir": str(ARTIFACT_DIR),
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source",
        choices=["postgres", "parquet"],
        default="postgres",
        help="Use PostgreSQL by default; Parquet supports an explicit offline run.",
    )
    arguments = parser.parse_args()
    print(json.dumps(_jsonable(run_forecasting(arguments.source)), indent=2))
