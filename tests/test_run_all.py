import tempfile
import unittest
from pathlib import Path

import pandas as pd

from run_all import CUSTOMER_DATA_LABEL, run_modules


def sample_data(days=50):
    rows = []
    for index, date in enumerate(pd.date_range("2024-01-01", periods=days)):
        rows.append({
            "Date": date,
            "Store_ID": "S1",
            "Product_ID": "P1",
            "Category": "Groceries",
            "Region": "North",
            "Inventory_Level": 100,
            "Units_Sold": 10 + index % 7,
            "Price": 20,
            "Discount_Pct": 5,
            "Holiday_Promo_Flag": 0,
            "Season": "Winter",
            "Unit_Cost_Assumed": 10,
            "Target_Segment": "Bargain Hunters",
            "Segment_Affinity": 0.9,
        })
    return pd.DataFrame(rows)


class ProjectRunnerTests(unittest.TestCase):
    def test_runs_modules_and_marks_synthetic_customer_outputs(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            result = run_modules(
                sample_data(),
                output_dir=Path(temp_dir),
                n_customers=50,
                forecast_test_days=7,
            )
            profiles = pd.read_csv(Path(temp_dir) / "customer_rfm_demo.csv")
            forecasts = pd.read_csv(Path(temp_dir) / "demand_forecasts.csv")
            approvals = pd.read_csv(Path(temp_dir) / "campaign_approvals.csv")
            self.assertEqual(result["inventory_product_store_rows"], 1)
            self.assertEqual(result["forecast_rows"], 7)
            self.assertEqual(result["promotion_recommendations"], 1)
            self.assertEqual(len(approvals), 1)
            self.assertTrue(profiles["Data_Label"].eq(CUSTOMER_DATA_LABEL).all())
            self.assertTrue((forecasts["Demand_Indication"].isin(["High", "Low", "Normal"])).all())
            self.assertTrue((Path(temp_dir) / "demand_forecast_metrics.json").exists())

    def test_rejects_dataset_missing_inventory_fields(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            with self.assertRaisesRegex(ValueError, "Inventory_Level"):
                run_modules(sample_data().drop(columns="Inventory_Level"), output_dir=Path(temp_dir))


if __name__ == "__main__":
    unittest.main()
