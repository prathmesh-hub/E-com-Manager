import unittest

import pandas as pd

from module4_promotion_recommendation import SEGMENT_DATA_LABEL, run
from module5_profitability_approval import approve_campaigns


class PromotionAndApprovalTests(unittest.TestCase):
    def setUp(self):
        self.source = pd.DataFrame([{
            "Date": "2024-01-01",
            "Store_ID": "S1",
            "Product_ID": "P1",
            "Target_Segment": "Bargain Hunters",
            "Segment_Affinity": 0.9,
            "Price": 100.0,
            "Unit_Cost_Assumed": 50.0,
            "Discount_Pct": 10.0,
        }])
        self.inventory = pd.DataFrame([{
            "Store_ID": "S1",
            "Product_ID": "P1",
            "Current_Stock": 100.0,
            "Avg_Daily_Demand": 10.0,
            "Inventory_Status": "Overstock",
        }])
        self.forecasts = pd.DataFrame([{
            "Store_ID": "S1",
            "Product_ID": "P1",
            "Predicted_7_Day_Demand": 35.0,
            "Demand_Indication": "Low",
        }])

    def test_weighted_score_is_bounded_and_explained(self):
        recommendations = run(self.source, self.inventory, self.forecasts)
        row = recommendations.iloc[0]
        self.assertEqual(row["Suggested_Discount_Pct"], 27.5)
        self.assertAlmostEqual(row["Recommendation_Score"], 81.16, places=2)
        self.assertEqual(row["Segment_Data_Label"], SEGMENT_DATA_LABEL)
        self.assertIn("Ranked by weighted score only", row["Recommendation_Reason"])

    def test_profit_margin_and_stock_constraints_reject_high_scores(self):
        recommendations = run(self.source, self.inventory, self.forecasts)
        recommendations.loc[0, "Unit_Cost_Assumed"] = 95
        recommendations.loc[0, "Recommendation_Score"] = 100
        result = approve_campaigns(recommendations, campaign_budget=10000)
        self.assertEqual(result.loc[0, "Campaign_Status"], "Rejected")
        self.assertIn("profit margin", result.loc[0, "Approval_Reason"])

        recommendations.loc[0, "Unit_Cost_Assumed"] = 50
        recommendations.loc[0, "Current_Stock"] = 20
        result = approve_campaigns(recommendations, campaign_budget=10000)
        self.assertIn("available stock", result.loc[0, "Approval_Reason"])

    def test_budget_is_shared_and_manager_approval_is_pending(self):
        recommendations = pd.DataFrame([
            {
                "Store_ID": "S1", "Product_ID": "P1", "Price": 100.0,
                "Unit_Cost_Assumed": 50.0, "Suggested_Discount_Pct": 10.0,
                "Predicted_7_Day_Demand": 10.0, "Current_Stock": 20.0,
                "Recommendation_Score": 90.0,
            },
            {
                "Store_ID": "S1", "Product_ID": "P2", "Price": 100.0,
                "Unit_Cost_Assumed": 50.0, "Suggested_Discount_Pct": 20.0,
                "Predicted_7_Day_Demand": 10.0, "Current_Stock": 20.0,
                "Recommendation_Score": 80.0,
            },
        ])
        result = approve_campaigns(recommendations, campaign_budget=150)
        by_product = result.set_index("Product_ID")
        self.assertEqual(by_product.loc["P1", "Campaign_Status"], "Approved")
        self.assertEqual(by_product.loc["P2", "Campaign_Status"], "Rejected")
        self.assertIn("remaining budget", by_product.loc["P2", "Approval_Reason"])

        pending = approve_campaigns(recommendations.iloc[[1]], campaign_budget=500)
        self.assertEqual(pending.iloc[0]["Campaign_Status"], "Pending Manager Approval")
        self.assertTrue(pending.iloc[0]["Manager_Approval_Required"])

    def test_stock_check_modes_and_evaluate(self):
        recommendations = run(self.source, self.inventory, self.forecasts)
        recommendations["Current_Stock"] = 20.0
        recommendations["Units_Ordered"] = 5.0
        strict = approve_campaigns(recommendations, campaign_budget=10000, stock_check_mode="7d_on_hand")
        self.assertEqual(strict.iloc[0]["Campaign_Status"], "Rejected")

        replenished = approve_campaigns(recommendations, campaign_budget=10000, stock_check_mode="with_replenishment")
        self.assertEqual(replenished.iloc[0]["Campaign_Status"], "Pending Manager Approval")

        daily_cov = approve_campaigns(recommendations, campaign_budget=10000, stock_check_mode="daily_cover")
        self.assertEqual(daily_cov.iloc[0]["Campaign_Status"], "Pending Manager Approval")
        summary = __import__("module5_profitability_approval").evaluate(daily_cov, campaign_budget=10000)
        self.assertEqual(summary["pending_manager_approval_count"], 1)


if __name__ == "__main__":
    unittest.main()
