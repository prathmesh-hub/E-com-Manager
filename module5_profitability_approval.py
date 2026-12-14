"""Module 5 - enforce discount, margin, inventory, budget, and approval rules."""
import numpy as np
import pandas as pd

import config


def approve_campaigns(recommendations, campaign_budget=config.CAMPAIGN_BUDGET,
                      max_discount_pct=config.MAX_DISCOUNT_PCT,
                      minimum_margin_pct=config.MIN_PROFIT_MARGIN_PCT,
                      manager_approval_discount_pct=config.MANAGER_APPROVAL_DISCOUNT_PCT):
    """Validate ranked proposals and reserve a shared campaign budget in score order."""
    required = {
        "Store_ID", "Product_ID", "Price", "Unit_Cost_Assumed",
        "Suggested_Discount_Pct", "Predicted_7_Day_Demand", "Current_Stock",
        "Recommendation_Score",
    }
    missing = sorted(required.difference(recommendations.columns))
    if missing:
        raise ValueError(f"Recommendations are missing approval inputs: {', '.join(missing)}")
    limits = [campaign_budget, max_discount_pct, minimum_margin_pct, manager_approval_discount_pct]
    if not np.isfinite(np.asarray(limits, dtype=float)).all():
        raise ValueError("Campaign budget and approval limits must be finite numbers.")
    if (campaign_budget < 0 or max_discount_pct < 0 or minimum_margin_pct < 0
            or manager_approval_discount_pct < 0):
        raise ValueError("Campaign budget and financial limits cannot be negative.")
    if recommendations.duplicated(["Store_ID", "Product_ID"]).any():
        raise ValueError("Only one promotion proposal per store/product may be approved at a time.")

    proposals = recommendations.copy()
    numeric = [
        "Price", "Unit_Cost_Assumed", "Suggested_Discount_Pct",
        "Predicted_7_Day_Demand", "Current_Stock", "Recommendation_Score",
    ]
    for column in numeric:
        proposals[column] = pd.to_numeric(proposals[column], errors="coerce")
        if proposals[column].isna().any() or not np.isfinite(proposals[column]).all():
            raise ValueError(f"{column} must contain finite numeric values.")
    proposals = proposals.sort_values(
        "Recommendation_Score", ascending=False, kind="stable"
    ).reset_index(drop=True)

    remaining_budget = float(campaign_budget)
    results = []
    for row in proposals.to_dict("records"):
        price = float(row["Price"])
        cost = float(row["Unit_Cost_Assumed"])
        discount_pct = float(row["Suggested_Discount_Pct"])
        forecast_units = float(row["Predicted_7_Day_Demand"])
        stock = float(row["Current_Stock"])
        issues = []
        if price <= 0:
            issues.append("original price must be greater than zero")
            discounted_price = 0.0
            profit_per_unit = 0.0
            margin_pct = 0.0
        else:
            discounted_price = price * (1 - discount_pct / 100)
            if discounted_price <= 0:
                issues.append("discounted price must be greater than zero")
                profit_per_unit = 0.0
                margin_pct = 0.0
            else:
                profit_per_unit = discounted_price - cost
                margin_pct = profit_per_unit / discounted_price * 100

        if discount_pct <= 0:
            issues.append("discount must be greater than zero")
        if discount_pct > max_discount_pct:
            issues.append(f"discount exceeds permitted limit of {max_discount_pct:g}%")
        if margin_pct < minimum_margin_pct:
            issues.append(f"profit margin is below the required {minimum_margin_pct:g}%")
        if forecast_units < 0 or stock < 0:
            issues.append("forecast demand and stock must be non-negative")
        elif forecast_units > stock:
            issues.append("available stock is below the 7-day forecast")

        fulfillable_units = min(max(forecast_units, 0.0), max(stock, 0.0))
        campaign_cost = max(price - discounted_price, 0.0) * fulfillable_units
        if campaign_cost > remaining_budget + 1e-9:
            issues.append("campaign exceeds the remaining budget")

        manager_required = discount_pct > manager_approval_discount_pct
        if issues:
            status = "Rejected"
            final_discount = 0.0
            reason = "; ".join(issues)
        else:
            remaining_budget -= campaign_cost
            final_discount = discount_pct
            if manager_required:
                status = "Pending Manager Approval"
                reason = (
                    f"Financial, stock, and budget checks passed; discount exceeds the "
                    f"{manager_approval_discount_pct:g}% manager-approval threshold."
                )
            else:
                status = "Approved"
                reason = "Discount, margin, inventory, and budget constraints passed."

        results.append({
            **row,
            "Discounted_Price": round(discounted_price, 2),
            "Profit_Per_Unit": round(profit_per_unit, 2),
            "Profit_Margin_Pct": round(margin_pct, 2),
            "Campaign_Budget_Used": round(campaign_cost, 2),
            "Campaign_Budget_Remaining": round(remaining_budget, 2),
            "Estimated_Profit": round(profit_per_unit * fulfillable_units, 2),
            "Final_Recommended_Discount_Pct": round(final_discount, 2),
            "Manager_Approval_Required": manager_required,
            "Campaign_Status": status,
            "Approved": status == "Approved",
            "Approval_Reason": reason,
        })
    return pd.DataFrame(results)
