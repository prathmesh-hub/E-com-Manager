"""Run Modules 1-5 against the unified retail dataset."""
import argparse
import json

import pandas as pd

import config
import module1_customer_intelligence as customer_module
import module2_inventory_intelligence as inventory_module
import module3_demand_forecasting as forecast_module
import module4_promotion_recommendation as promotion_module
import module5_profitability_approval as approval_module

CUSTOMER_DATA_LABEL = "SYNTHETIC DEMO - NOT REAL CUSTOMER DATA"
INVENTORY_COLUMNS = [
    "Date", "Store_ID", "Product_ID", "Category", "Region",
    "Inventory_Level", "Units_Sold",
]


def run_modules(df, output_dir=config.OUTPUT_DIR, n_customers=config.N_CUSTOMERS,
                forecast_test_days=config.FORECAST_TEST_DAYS,
                campaign_budget=config.CAMPAIGN_BUDGET,
                stock_check_mode="7d_on_hand"):
    """Run all five modules and save their decision-support outputs."""
    missing = sorted(set(INVENTORY_COLUMNS).difference(df.columns))
    if missing:
        raise ValueError(f"Dataset is missing required columns: {', '.join(missing)}")
    dates = pd.to_datetime(df["Date"], errors="coerce")
    if dates.isna().any():
        raise ValueError("Date must contain valid dates for every dataset row.")
    snapshot_date = dates.max().normalize() + pd.Timedelta(days=1)

    transactions, truth = customer_module.generate_synthetic_transactions(
        snapshot_date, n_customers=n_customers
    )
    customer_profiles, segment_summary = customer_module.run(transactions, snapshot_date)
    customer_metrics = customer_module.evaluate_clustering(customer_profiles, truth=truth)
    customer_profiles["Data_Label"] = CUSTOMER_DATA_LABEL
    segment_summary["Data_Label"] = CUSTOMER_DATA_LABEL

    inventory = inventory_module.run(df[INVENTORY_COLUMNS], as_of=dates.max())
    inventory_metrics = inventory_module.evaluate(inventory, source_df=df)
    forecasts, evaluation = forecast_module.run(df, test_days=forecast_test_days)
    recommendations = promotion_module.run(df, inventory, forecasts)
    promotion_metrics = promotion_module.evaluate(recommendations)
    approvals = approval_module.approve_campaigns(
        recommendations, campaign_budget=campaign_budget, stock_check_mode=stock_check_mode
    )
    approval_metrics = approval_module.evaluate(approvals, campaign_budget=campaign_budget)

    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "customer_profiles": output_dir / "customer_rfm_demo.csv",
        "customer_segments": output_dir / "customer_segments_demo.csv",
        "inventory": output_dir / "inventory_overview.csv",
        "forecasts": output_dir / "demand_forecasts.csv",
        "recommendations": output_dir / "promotion_recommendations.csv",
        "campaign_approvals": output_dir / "campaign_approvals.csv",
        "customer_metrics": output_dir / "customer_segmentation_metrics.json",
        "inventory_metrics": output_dir / "inventory_metrics.json",
        "forecast_metrics": output_dir / "demand_forecast_metrics.json",
        "promotion_metrics": output_dir / "promotion_metrics.json",
        "approval_metrics": output_dir / "approval_metrics.json",
    }
    customer_profiles.to_csv(outputs["customer_profiles"], index=False)
    segment_summary.to_csv(outputs["customer_segments"], index=False)
    inventory.to_csv(outputs["inventory"], index=False)
    forecasts.to_csv(outputs["forecasts"], index=False)
    recommendations.to_csv(outputs["recommendations"], index=False)
    approvals.to_csv(outputs["campaign_approvals"], index=False)
    outputs["customer_metrics"].write_text(json.dumps({
        "data_label": CUSTOMER_DATA_LABEL,
        "snapshot_date": str(snapshot_date.date()),
        "customer_count": int(len(customer_profiles)),
        "cluster_count": int(customer_profiles["cluster"].nunique()),
        **customer_metrics,
        "limitation": "The dataset has no customer-level purchase history; customer records are synthetic.",
    }, indent=2, allow_nan=False), encoding="utf-8")
    outputs["inventory_metrics"].write_text(
        json.dumps(inventory_metrics, indent=2, allow_nan=False), encoding="utf-8"
    )
    outputs["forecast_metrics"].write_text(
        json.dumps(evaluation, indent=2, allow_nan=False), encoding="utf-8"
    )
    outputs["promotion_metrics"].write_text(
        json.dumps(promotion_metrics, indent=2, allow_nan=False), encoding="utf-8"
    )
    outputs["approval_metrics"].write_text(
        json.dumps(approval_metrics, indent=2, allow_nan=False), encoding="utf-8"
    )
    return {
        "dataset_rows": int(len(df)),
        "dataset_date_range": [str(dates.min().date()), str(dates.max().date())],
        "synthetic_customer_count": int(len(customer_profiles)),
        "inventory_product_store_rows": int(len(inventory)),
        "forecast_rows": int(len(forecasts)),
        "promotion_recommendations": int(len(recommendations)),
        "approved_campaigns": int(approvals["Approved"].sum()),
        "pending_manager_approval": int((approvals["Campaign_Status"] == "Pending Manager Approval").sum()),
        "rejected_campaigns": int((approvals["Campaign_Status"] == "Rejected").sum()),
        "campaign_budget": float(campaign_budget),
        "customer_metrics": customer_metrics,
        "inventory_metrics": inventory_metrics,
        "forecast_metrics": evaluation,
        "promotion_metrics": promotion_metrics,
        "approval_metrics": approval_metrics,
        "outputs": {name: str(path) for name, path in outputs.items()},
    }


def main():
    parser = argparse.ArgumentParser(description="Run RetailIQ Modules 1-5.")
    parser.add_argument("dataset", nargs="?", help="CSV path (defaults to config.find_dataset()).")
    parser.add_argument(
        "--campaign-budget",
        type=float,
        default=config.CAMPAIGN_BUDGET,
        help="Total promotion discount budget (default is a configurable demo assumption).",
    )
    parser.add_argument(
        "--stock-check-mode",
        choices=approval_module.STOCK_CHECK_MODES,
        default="7d_on_hand",
        help="Inventory feasibility mode for Module 5 campaign approval.",
    )
    args = parser.parse_args()
    dataset_path = config.find_dataset(args.dataset)
    if not dataset_path.exists():
        parser.error(
            f"Dataset not found: {dataset_path}. Place {config.DATASET_NAME} in the project "
            "root or data folder, or pass its path."
        )
    result = run_modules(
        pd.read_csv(dataset_path),
        campaign_budget=args.campaign_budget,
        stock_check_mode=args.stock_check_mode,
    )
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
