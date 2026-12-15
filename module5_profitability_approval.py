"""Module 5 - enforce discount, margin, inventory, budget, and approval rules."""
import numpy as np
import pandas as pd

import config


STOCK_CHECK_MODES = ("7d_on_hand", "with_replenishment", "daily_cover")


def approve_campaigns(recommendations, campaign_budget=config.CAMPAIGN_BUDGET,
                      max_discount_pct=config.MAX_DISCOUNT_PCT,
                      minimum_margin_pct=config.MIN_PROFIT_MARGIN_PCT,
                      manager_approval_discount_pct=config.MANAGER_APPROVAL_DISCOUNT_PCT,
                      stock_check_mode="7d_on_hand"):
    """Validate ranked proposals and reserve a shared campaign budget in score order."""
    if stock_check_mode not in STOCK_CHECK_MODES:
        raise ValueError(f"Unsupported stock_check_mode: {stock_check_mode}")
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
        units_ordered = float(row.get("Units_Ordered", 0.0) or 0.0)
        if stock_check_mode == "with_replenishment":
            effective_stock = stock + 6.0 * max(units_ordered, 0.0)
            required_units = forecast_units
            stock_label = "available stock + 6-day replenishment is below the 7-day forecast"
        elif stock_check_mode == "daily_cover":
            effective_stock = stock
            required_units = forecast_units / 7.0
            stock_label = "available stock is below the predicted daily demand"
        else:
            effective_stock = stock
            required_units = forecast_units
            stock_label = "available stock is below the 7-day forecast"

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
        elif required_units > effective_stock:
            issues.append(stock_label)

        fulfillable_units = min(max(forecast_units, 0.0), max(effective_stock, 0.0))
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


def evaluate(approvals, campaign_budget=config.CAMPAIGN_BUDGET):
    """Summarize campaign approval outcomes, budget utilization, and profitability."""
    if approvals.empty:
        return {"total_proposals": 0}
    passed = approvals[approvals["Campaign_Status"] != "Rejected"]
    budget_used = float(passed["Campaign_Budget_Used"].sum())
    return {
        "method": "Business Rules + Financial & Inventory Constraints",
        "total_proposals": int(len(approvals)),
        "approved_count": int((approvals["Campaign_Status"] == "Approved").sum()),
        "pending_manager_approval_count": int((approvals["Campaign_Status"] == "Pending Manager Approval").sum()),
        "rejected_count": int((approvals["Campaign_Status"] == "Rejected").sum()),
        "campaign_budget": float(campaign_budget),
        "budget_used": round(budget_used, 2),
        "budget_remaining": round(max(float(campaign_budget) - budget_used, 0.0), 2),
        "estimated_profit_passed": round(float(passed["Estimated_Profit"].sum()), 2),
        "avg_profit_margin_pct": round(float(approvals["Profit_Margin_Pct"].mean()), 2),
    }
