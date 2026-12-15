"""Module 4 - rank promotion opportunities with transparent weighted scoring."""
import numpy as np
import pandas as pd

import config

KEYS = ["Store_ID", "Product_ID"]
SEGMENT_DATA_LABEL = "UNVERIFIED DATASET SEGMENT INPUT"
INVENTORY_SCORES = {
    "Stockout risk": 0.0,
    "Healthy": 50.0,
    "Overstock": 100.0,
}


def _validate_weights(weights):
    expected = {"customer_relevance", "inventory_suitability", "demand_opportunity", "profitability"}
    if set(weights) != expected:
        raise ValueError(f"Scoring weights must contain exactly: {', '.join(sorted(expected))}.")
    values = np.asarray(list(weights.values()), dtype=float)
    if not np.isfinite(values).all() or (values < 0).any() or not np.isclose(values.sum(), 1.0):
        raise ValueError("Scoring weights must be finite, non-negative, and sum to 1.")


def run(df, inventory, forecasts, weights=config.PROMOTION_SCORE_WEIGHTS):
    """Score and rank product/store opportunities; scores do not approve campaigns."""
    _validate_weights(weights)
    required_source = {
        "Date", *KEYS, "Target_Segment", "Segment_Affinity",
        "Price", "Unit_Cost_Assumed", "Discount_Pct",
    }
    missing = sorted(required_source.difference(df.columns))
    if missing:
        raise ValueError(f"Dataset is missing promotion inputs: {', '.join(missing)}")
    required_inventory = set(KEYS + [
        "Current_Stock", "Avg_Daily_Demand", "Inventory_Status",
    ])
    missing = sorted(required_inventory.difference(inventory.columns))
    if missing:
        raise ValueError(f"Inventory results are missing: {', '.join(missing)}")
    required_forecast = set(KEYS + ["Predicted_7_Day_Demand", "Demand_Indication"])
    missing = sorted(required_forecast.difference(forecasts.columns))
    if missing:
        raise ValueError(f"Forecast results are missing: {', '.join(missing)}")

    source = df.copy()
    source["Date"] = pd.to_datetime(source["Date"], errors="coerce")
    if source["Date"].isna().any():
        raise ValueError("Date must contain valid dates for every promotion input row.")
    latest = source.sort_values("Date").groupby(KEYS, as_index=False).tail(1)
    inventory_cols = KEYS + ["Current_Stock", "Avg_Daily_Demand", "Inventory_Status"]
    forecast_cols = KEYS + ["Predicted_7_Day_Demand", "Demand_Indication"]
    forecast_summary = forecasts[forecast_cols].drop_duplicates(KEYS)
    candidates = (latest.merge(inventory[inventory_cols], on=KEYS, validate="one_to_one")
                  .merge(forecast_summary, on=KEYS, validate="one_to_one"))

    numeric = [
        "Segment_Affinity", "Price", "Unit_Cost_Assumed", "Discount_Pct",
        "Current_Stock", "Avg_Daily_Demand", "Predicted_7_Day_Demand",
    ]
    for column in numeric:
        candidates[column] = pd.to_numeric(candidates[column], errors="coerce")
        if candidates[column].isna().any() or not np.isfinite(candidates[column]).all():
            raise ValueError(f"{column} must contain finite numeric values.")
    if (candidates["Price"] <= 0).any():
        raise ValueError("Price must be greater than zero for promotion scoring.")
    if not candidates["Segment_Affinity"].between(0, 1).all():
        raise ValueError("Segment_Affinity must be between 0 and 1.")
    if not candidates["Discount_Pct"].between(0, 100).all():
        raise ValueError("Discount_Pct must be between 0 and 100.")
    if (candidates[["Current_Stock", "Avg_Daily_Demand", "Predicted_7_Day_Demand"]] < 0).any().any():
        raise ValueError("Inventory and demand values cannot be negative.")
    if candidates["Target_Segment"].isna().any():
        raise ValueError("Target_Segment must be provided for every promotion opportunity.")
    if not candidates["Inventory_Status"].isin(INVENTORY_SCORES).all():
        raise ValueError("Inventory_Status contains an unsupported status.")

    candidates["Customer_Relevance_Score"] = candidates["Segment_Affinity"] * 100
    candidates["Inventory_Suitability_Score"] = candidates["Inventory_Status"].map(INVENTORY_SCORES)
    predicted_daily = candidates["Predicted_7_Day_Demand"] / 7
    ratio = predicted_daily.div(candidates["Avg_Daily_Demand"].replace(0, np.nan))
    candidates["Demand_Opportunity_Score"] = np.where(
        ratio.isna(),
        50.0,
        np.clip(100 * (1 - ratio / 2), 0, 100),
    )
    suggested_discount = (
        config.PROMOTION_BASE_DISCOUNT_PCT
        + candidates["Inventory_Suitability_Score"] * config.PROMOTION_INVENTORY_DISCOUNT_FACTOR
        + candidates["Demand_Opportunity_Score"] * config.PROMOTION_DEMAND_DISCOUNT_FACTOR
    )
    candidates["Suggested_Discount_Pct"] = np.minimum(
        config.MAX_DISCOUNT_PCT,
        np.maximum(candidates["Discount_Pct"], suggested_discount),
    )
    discounted_price = candidates["Price"] * (1 - candidates["Suggested_Discount_Pct"] / 100)
    unit_margin = np.where(
        discounted_price > 0,
        (discounted_price - candidates["Unit_Cost_Assumed"]) / discounted_price * 100,
        0.0,
    )
    candidates["Profitability_Score"] = np.clip(unit_margin, 0, 100)
    component_columns = {
        "customer_relevance": "Customer_Relevance_Score",
        "inventory_suitability": "Inventory_Suitability_Score",
        "demand_opportunity": "Demand_Opportunity_Score",
        "profitability": "Profitability_Score",
    }
    candidates["Recommendation_Score"] = sum(
        candidates[column] * weights[name]
        for name, column in component_columns.items()
    ).round(2)
    candidates["Target_Customer_Segment"] = candidates["Target_Segment"].astype(str)
    candidates["Segment_Data_Label"] = SEGMENT_DATA_LABEL
    candidates["Recommendation_Reason"] = candidates.apply(
        lambda row: (
            f"{row['Inventory_Status']} inventory; suggested discount "
            f"{row['Suggested_Discount_Pct']:.1f}%; forecast demand opportunity score "
            f"{row['Demand_Opportunity_Score']:.1f}/100; segment affinity "
            f"{row['Segment_Affinity']:.2f}; projected margin score "
            f"{row['Profitability_Score']:.1f}/100. Ranked by weighted score only."
        ),
        axis=1,
    )
    return candidates.sort_values(
        ["Recommendation_Score"] + KEYS, ascending=[False, True, True]
    ).reset_index(drop=True)


def evaluate(recommendations):
    """Summarize promotion ranking scores, inventory alignment, and segment coverage."""
    if recommendations.empty:
        return {"total_opportunities": 0}
    by_status = (
        recommendations.groupby("Inventory_Status")["Recommendation_Score"]
        .mean()
        .round(2)
        .to_dict()
    )
    top_25 = recommendations.head(25)
    return {
        "method": "Weighted Scoring (0.35C + 0.30I + 0.20D + 0.15P)",
        "total_opportunities": int(len(recommendations)),
        "mean_recommendation_score": round(float(recommendations["Recommendation_Score"].mean()), 2),
        "top_recommendation_score": round(float(recommendations["Recommendation_Score"].max()), 2),
        "avg_suggested_discount_pct": round(float(recommendations["Suggested_Discount_Pct"].mean()), 2),
        "mean_score_by_inventory_status": by_status,
        "top_25_overstock_count": int((top_25["Inventory_Status"] == "Overstock").sum()),
        "unique_segments_targeted": int(recommendations["Target_Customer_Segment"].nunique()),
    }
