"""Module 3 - daily store-product demand forecasting with a Random Forest."""
import argparse
import json

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

import config

TARGET = "Units_Sold"
DATE = "Date"
LAGS = (1, 7, 14, 28)
WINDOWS = (7, 28)
OPTIONAL_NUMERIC_FEATURES = (
    "Price", "Discount_Pct", "Holiday_Promo_Flag", "Inventory_Level"
)
OPTIONAL_CATEGORICAL_FEATURES = ("Category", "Region", "Season")


def _validate_input(df):
    required = {DATE, "Product_ID", TARGET}
    missing = sorted(required.difference(df.columns))
    if missing:
        raise ValueError(f"Dataset is missing required columns: {', '.join(missing)}")
    if df.empty:
        raise ValueError("Dataset contains no rows.")

    data = df.copy()
    data[DATE] = pd.to_datetime(data[DATE], errors="coerce").dt.normalize()
    data[TARGET] = pd.to_numeric(data[TARGET], errors="coerce")
    if data[[DATE, "Product_ID", TARGET]].isna().any().any():
        raise ValueError("Date, Product_ID, and Units_Sold must not contain missing or invalid values.")
    if not np.isfinite(data[TARGET].to_numpy(dtype=float)).all():
        raise ValueError("Units_Sold must contain only finite numeric values.")
    return data


def prepare_daily_series(df):
    """Aggregate to daily product/store observations and build past-only features."""
    data = _validate_input(df)
    keys = ["Store_ID", "Product_ID"] if "Store_ID" in data.columns else ["Product_ID"]
    aggregations = {TARGET: "sum"}
    for column in OPTIONAL_NUMERIC_FEATURES:
        if column in data.columns:
            data[column] = pd.to_numeric(data[column], errors="coerce")
            aggregations[column] = "max" if column == "Holiday_Promo_Flag" else "mean"
    for column in OPTIONAL_CATEGORICAL_FEATURES:
        if column in data.columns:
            aggregations[column] = "first"

    daily = (data.groupby([DATE] + keys, as_index=False, dropna=False)
             .agg(aggregations)
             .sort_values(keys + [DATE])
             .reset_index(drop=True))

    for _, group in daily.groupby(keys, sort=False):
        dates = group[DATE]
        if len(dates) > 1 and not dates.diff().dropna().eq(pd.Timedelta(days=1)).all():
            raise ValueError(
                "Each product/store series must have one observation per calendar day; "
                "missing dates are not treated as zero sales."
            )

    grouped_sales = daily.groupby(keys, sort=False)[TARGET]
    for lag in LAGS:
        daily[f"lag_{lag}"] = grouped_sales.shift(lag)
    for window in WINDOWS:
        daily[f"ma_{window}"] = grouped_sales.transform(
            lambda values: values.shift(1).rolling(window, min_periods=window).mean()
        )
    daily["Day_of_Week"] = daily[DATE].dt.day_of_week
    daily["Month"] = daily[DATE].dt.month

    numeric_features = [f"lag_{lag}" for lag in LAGS]
    numeric_features += [f"ma_{window}" for window in WINDOWS]
    numeric_features += ["Day_of_Week", "Month"]
    numeric_features += [c for c in OPTIONAL_NUMERIC_FEATURES if c in daily.columns]
    categorical_features = keys + [c for c in OPTIONAL_CATEGORICAL_FEATURES if c in daily.columns]
    feature_columns = numeric_features + categorical_features

    model_data = daily.dropna(subset=[f"lag_{lag}" for lag in LAGS] +
                              [f"ma_{window}" for window in WINDOWS]).copy()
    for column in categorical_features:
        model_data[column] = model_data[column].fillna("__missing__").astype(str)
    return daily, model_data, keys, numeric_features, categorical_features, feature_columns


def metrics(y_true, y_pred):
    """Return standard regression metrics, with non-finite R2 represented as None."""
    actual = np.asarray(y_true, dtype=float)
    predicted = np.maximum(np.asarray(y_pred, dtype=float), 0)
    if actual.size == 0 or actual.shape != predicted.shape:
        raise ValueError("Actual and predicted values must be non-empty arrays of equal shape.")
    rmse = float(np.sqrt(mean_squared_error(actual, predicted)))
    mae = float(mean_absolute_error(actual, predicted))
    r2 = float(r2_score(actual, predicted)) if actual.size > 1 and np.var(actual) > 0 else None
    total_actual = float(np.sum(np.abs(actual)))
    wape_pct = float(np.sum(np.abs(actual - predicted)) / total_actual * 100.0) if total_actual > 0 else None
    accuracy_pct = float(max(0.0, 100.0 - wape_pct)) if wape_pct is not None else None
    return {
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
        "WAPE_Pct": round(wape_pct, 2) if wape_pct is not None else None,
        "Accuracy_Pct": round(accuracy_pct, 2) if accuracy_pct is not None else None,
    }


def _make_model(numeric_features, categorical_features):
    numeric = Pipeline([("imputer", SimpleImputer(strategy="median"))])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("one_hot", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocessor = ColumnTransformer([
        ("numeric", numeric, numeric_features),
        ("categorical", categorical, categorical_features),
    ])
    return Pipeline([
        ("features", preprocessor),
        ("regressor", RandomForestRegressor(
            n_estimators=80,
            max_depth=12,
            min_samples_leaf=3,
            random_state=config.FORECAST_RANDOM_STATE,
            n_jobs=-1,
        )),
    ])


def _feature_row(history, forecast_date, keys, numeric_features, categorical_features):
    row = {key: history[key].iloc[-1] for key in keys}
    row.update({
        f"lag_{lag}": float(history[TARGET].iloc[-lag])
        for lag in LAGS
    })
    for window in WINDOWS:
        row[f"ma_{window}"] = float(history[TARGET].iloc[-window:].mean())
    row["Day_of_Week"] = forecast_date.day_of_week
    row["Month"] = forecast_date.month
    for column in OPTIONAL_NUMERIC_FEATURES:
        if column in numeric_features:
            row[column] = history[column].iloc[-1]
    for column in OPTIONAL_CATEGORICAL_FEATURES:
        if column in categorical_features:
            row[column] = history[column].iloc[-1]
    for column in categorical_features:
        row[column] = str(row[column]) if pd.notna(row[column]) else "__missing__"
    return row


def _forecast_future(model, daily, keys, numeric_features, categorical_features,
                    feature_columns, horizon):
    records = []
    series_states = []
    for _, group in daily.groupby(keys, sort=False):
        group = group.sort_values(DATE).reset_index(drop=True)
        history = group.tail(max(LAGS)).copy().reset_index(drop=True)
        if len(history) < max(LAGS):
            raise ValueError("At least 28 daily observations are required for every product/store.")
        series_states.append({
            "history": history,
            "last_date": group[DATE].iloc[-1],
        })

    for day in range(1, horizon + 1):
        feature_rows = []
        forecast_dates = []
        for state in series_states:
            forecast_date = state["last_date"] + pd.Timedelta(days=day)
            row = _feature_row(
                state["history"], forecast_date, keys, numeric_features, categorical_features
            )
            feature_rows.append(row)
            forecast_dates.append(forecast_date)

        predictions = np.maximum(
            model.predict(pd.DataFrame(feature_rows, columns=feature_columns)), 0
        )
        for state, row, forecast_date, predicted in zip(
                series_states, feature_rows, forecast_dates, predictions):
            records.append({
                DATE: forecast_date,
                **{key: row[key] for key in keys},
                "Predicted_Daily_Demand": round(float(predicted), 2),
            })
            history = state["history"]
            next_row = {column: history[column].iloc[-1] for column in history.columns}
            next_row.update({DATE: forecast_date, TARGET: predicted})
            state["history"] = (pd.concat([history, pd.DataFrame([next_row])], ignore_index=True)
                                .tail(max(LAGS))
                                .reset_index(drop=True))

    forecasts = pd.DataFrame(records)
    forecasts["Predicted_Horizon_Demand"] = forecasts.groupby(keys)["Predicted_Daily_Demand"].transform("sum").round(2)
    if horizon == 7:
        forecasts["Predicted_7_Day_Demand"] = forecasts["Predicted_Horizon_Demand"]
    average_forecast = forecasts.groupby(keys)["Predicted_Daily_Demand"].transform("mean")
    recent_average = (daily.sort_values(DATE).groupby(keys, as_index=False).tail(max(LAGS))
                      .groupby(keys, as_index=False)[TARGET].mean()
                      .rename(columns={TARGET: "Recent_Average_Demand"}))
    comparison = forecasts.merge(recent_average, on=keys, how="left")["Recent_Average_Demand"].to_numpy()
    forecasts["Demand_Indication"] = np.select(
        [
            average_forecast.to_numpy() > comparison * config.FORECAST_HIGH_DEMAND_RATIO,
            average_forecast.to_numpy() < comparison * config.FORECAST_LOW_DEMAND_RATIO,
        ],
        ["High", "Low"],
        default="Normal",
    )
    return forecasts


def run(df, horizon=config.FORECAST_HORIZON_DAYS, test_days=config.FORECAST_TEST_DAYS):
    """Evaluate chronologically, refit on all history, and forecast future daily demand."""
    if horizon < 1 or test_days < 1:
        raise ValueError("Forecast horizon and test window must both be positive.")
    daily, model_data, keys, numeric, categorical, features = prepare_daily_series(df)
    dates = np.sort(model_data[DATE].unique())
    if len(dates) <= test_days:
        raise ValueError(f"At least {test_days + 1} feature-ready dates are needed for evaluation.")
    cutoff = dates[-(test_days + 1)]
    train = model_data[model_data[DATE] <= cutoff]
    test = model_data[model_data[DATE] > cutoff]
    if train.empty or test.empty:
        raise ValueError("Unable to create a non-empty chronological train/test split.")

    evaluation_model = _make_model(numeric, categorical)
    evaluation_model.fit(train[features], train[TARGET])
    predicted = np.maximum(evaluation_model.predict(test[features]), 0)
    rf_metrics = metrics(test[TARGET], predicted)
    naive_metrics = metrics(test[TARGET], test["lag_1"])
    seasonal_metrics = metrics(test[TARGET], test["lag_7"])

    feature_names = evaluation_model.named_steps["features"].get_feature_names_out()
    importances = evaluation_model.named_steps["regressor"].feature_importances_
    top_features = [
        {"feature": str(name).split("__", 1)[-1], "importance": round(float(val), 4)}
        for name, val in sorted(zip(feature_names, importances), key=lambda pair: -pair[1])[:10]
    ]

    evaluation = {
        "algorithm": "RandomForestRegressor",
        "train_end": str(pd.Timestamp(train[DATE].max()).date()),
        "test_start": str(pd.Timestamp(test[DATE].min()).date()),
        "test_end": str(pd.Timestamp(test[DATE].max()).date()),
        "test_days": int(test[DATE].nunique()),
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "RandomForest": rf_metrics,
        "Naive_Lag_1": naive_metrics,
        "Seasonal_Naive_Lag_7": seasonal_metrics,
        "MAE_Improvement_vs_Naive_Pct": round(
            (naive_metrics["MAE"] - rf_metrics["MAE"]) / max(naive_metrics["MAE"], 1e-9) * 100.0, 2
        ),
        "RMSE_Improvement_vs_Naive_Pct": round(
            (naive_metrics["RMSE"] - rf_metrics["RMSE"]) / max(naive_metrics["RMSE"], 1e-9) * 100.0, 2
        ),
        "top_feature_importances": top_features,
    }

    final_model = _make_model(numeric, categorical)
    final_model.fit(model_data[features], model_data[TARGET])
    forecasts = _forecast_future(
        final_model, daily, keys, numeric, categorical, features, horizon
    )
    evaluation["forecast_horizon_days"] = int(horizon)
    evaluation["future_context_assumption"] = (
        "Price, discount, promotion flag, inventory snapshot, category, region, and "
        "season are carried forward from each product/store's latest observation; future "
        "calendar features are recalculated. This assumes those business inputs remain unchanged."
    )
    return forecasts, evaluation


def holdout_comparison(df, test_days=config.FORECAST_TEST_DAYS):
    """Return chronological holdout actual vs RandomForest predicted daily demand."""
    daily, model_data, keys, numeric, categorical, features = prepare_daily_series(df)
    dates = np.sort(model_data[DATE].unique())
    if len(dates) <= test_days:
        raise ValueError(f"At least {test_days + 1} feature-ready dates are needed for evaluation.")
    cutoff = dates[-(test_days + 1)]
    train = model_data[model_data[DATE] <= cutoff]
    test = model_data[model_data[DATE] > cutoff].copy()
    model = _make_model(numeric, categorical)
    model.fit(train[features], train[TARGET])
    test["Predicted_Units"] = np.round(np.maximum(model.predict(test[features]), 0), 2)
    cols = [DATE] + keys + [TARGET, "Predicted_Units", "lag_1", "lag_7"]
    return test[cols].sort_values(keys + [DATE]).reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate the Module 3 demand forecast.")
    parser.add_argument("dataset", nargs="?", help="CSV path (defaults to config.find_dataset()).")
    parser.add_argument("--horizon", type=int, default=config.FORECAST_HORIZON_DAYS)
    parser.add_argument("--test-days", type=int, default=config.FORECAST_TEST_DAYS)
    args = parser.parse_args()

    dataset_path = config.find_dataset(args.dataset)
    if not dataset_path.exists():
        parser.error(
            f"Dataset not found: {dataset_path}. Place {config.DATASET_NAME} in the data folder "
            "or pass its path."
        )
    output_dir = config.OUTPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    forecasts, evaluation = run(
        pd.read_csv(dataset_path), horizon=args.horizon, test_days=args.test_days
    )
    forecast_path = output_dir / "demand_forecasts.csv"
    metrics_path = output_dir / "demand_forecast_metrics.json"
    forecasts.to_csv(forecast_path, index=False)
    metrics_path.write_text(json.dumps(evaluation, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({
        "forecasts": str(forecast_path),
        "evaluation": str(metrics_path),
        "metrics": evaluation,
    }, indent=2))


if __name__ == "__main__":
    main()
