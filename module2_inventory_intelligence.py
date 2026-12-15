"""Module 2 - Inventory Intelligence (stock cover, safety stock, reorder point).

Input : daily store-product rows (Inventory_Level, Units_Sold, Category, ...)
Output: one row per store-product with cover, safety stock, reorder point and a
        Stockout risk / Healthy / Overstock status.
"""
import numpy as np
import pandas as pd

import config

KEYS = ["Store_ID", "Product_ID"]


def stock_cover(available_stock, avg_daily_demand):
    """Days the current stock will last."""
    return available_stock / np.maximum(avg_daily_demand, 1e-9)


def safety_stock(demand_std, lead_time_days, z=config.SERVICE_LEVEL_Z):
    """Extra stock held against demand swings during the supplier lead time."""
    return z * demand_std * np.sqrt(lead_time_days)


def reorder_point(avg_daily_demand, lead_time_days, safety):
    """ROP = (average daily demand x lead time) + safety stock."""
    return avg_daily_demand * lead_time_days + safety


def run(df, as_of=None, service_level_z=config.SERVICE_LEVEL_Z,
        low_cover_days=config.LOW_COVER_DAYS, high_cover_days=config.HIGH_COVER_DAYS):
    """Compute inventory metrics for every store-product as of a date (default: latest)."""
    df = df.copy()
    df["Date"] = pd.to_datetime(df["Date"])
    as_of = pd.Timestamp(as_of) if as_of is not None else df["Date"].max()
    hist = df[df["Date"] <= as_of].sort_values(KEYS + ["Date"])

    last = hist.groupby(KEYS).tail(1).set_index(KEYS)
    recent = hist.groupby(KEYS).tail(config.DEMAND_WINDOW_DAYS)
    volatile = hist.groupby(KEYS).tail(config.VOLATILITY_WINDOW_DAYS)

    out = pd.DataFrame({
        "Category": last["Category"],
        "Region": last["Region"],
        "Current_Stock": last["Inventory_Level"],
        "Avg_Daily_Demand": recent.groupby(KEYS)["Units_Sold"].mean(),
        "Demand_Std": volatile.groupby(KEYS)["Units_Sold"].std().fillna(0),
    })
    out["Weekly_Demand"] = out["Avg_Daily_Demand"] * 7
    out["Lead_Time_Days"] = out["Category"].map(config.LEAD_TIME_DAYS).fillna(config.DEFAULT_LEAD_TIME_DAYS)
    out["Safety_Stock"] = safety_stock(out["Demand_Std"], out["Lead_Time_Days"], z=service_level_z)
    out["Reorder_Point"] = reorder_point(out["Avg_Daily_Demand"], out["Lead_Time_Days"], out["Safety_Stock"])
    out["Stock_Cover_Days"] = stock_cover(out["Current_Stock"], out["Avg_Daily_Demand"])
    out["Reorder_Needed"] = out["Current_Stock"] <= out["Reorder_Point"]

    out["Inventory_Status"] = np.select(
        [out["Stock_Cover_Days"] < low_cover_days, out["Stock_Cover_Days"] > high_cover_days],
        ["Stockout risk", "Overstock"], default="Healthy")
    out["Suggested_Action"] = np.select(
        [out["Inventory_Status"] == "Stockout risk", out["Inventory_Status"] == "Overstock",
         out["Reorder_Needed"]],
        ["Replenish before promoting", "Candidate for promotion to clear stock", "Reorder soon"],
        default="No action")
    return out.round(2).reset_index()


def evaluate(inventory, source_df=None):
    """Return inventory risk summary and alignment metrics against dataset labels if present."""
    status_counts = inventory["Inventory_Status"].value_counts().to_dict()
    metrics_dict = {
        "method": "Stock Cover + Safety Stock + Reorder Point",
        "total_store_products": int(len(inventory)),
        "stockout_risk_count": int(status_counts.get("Stockout risk", 0)),
        "healthy_count": int(status_counts.get("Healthy", 0)),
        "overstock_count": int(status_counts.get("Overstock", 0)),
        "reorder_needed_count": int(inventory["Reorder_Needed"].sum()),
        "avg_stock_cover_days": round(float(inventory["Stock_Cover_Days"].mean()), 2),
        "avg_safety_stock": round(float(inventory["Safety_Stock"].mean()), 2),
        "avg_reorder_point": round(float(inventory["Reorder_Point"].mean()), 2),
    }
    if source_df is not None and {"Store_ID", "Product_ID", "Date"}.issubset(source_df.columns):
        latest = source_df.copy()
        latest["Date"] = pd.to_datetime(latest["Date"])
        latest = latest.sort_values("Date").groupby(KEYS, as_index=False).tail(1)
        merged = inventory.merge(latest, on=KEYS, how="inner")
        if "Stock_Status" in merged.columns and not merged.empty:
            mapped = merged["Inventory_Status"].map({
                "Stockout risk": "Low",
                "Healthy": "Healthy",
                "Overstock": "High",
            })
            metrics_dict["dataset_stock_status_agreement_pct"] = round(
                float((mapped == merged["Stock_Status"]).mean() * 100), 2
            )
        if "Days_of_Cover" in merged.columns and not merged.empty:
            doc = pd.to_numeric(merged["Days_of_Cover"], errors="coerce")
            valid = doc.notna()
            if valid.any():
                metrics_dict["days_of_cover_mae"] = round(
                    float(np.abs(merged.loc[valid, "Stock_Cover_Days"] - doc[valid]).mean()), 2
                )
    return metrics_dict


if __name__ == "__main__":
    import sys
    path = config.find_dataset(sys.argv[1] if len(sys.argv) > 1 else None)
    if not path.exists():
        sys.exit(f"Dataset not found: {path}\nPut {config.DATASET_NAME} in the 'data' folder, "
                 f"or run:  python module2_inventory_intelligence.py path/to/{config.DATASET_NAME}")
    data = pd.read_csv(path, usecols=["Date", "Store_ID", "Product_ID", "Category", "Region",
                                                  "Inventory_Level", "Units_Sold"])
    res = run(data)
    print(res["Inventory_Status"].value_counts())
    print(res.head().to_string(index=False))
