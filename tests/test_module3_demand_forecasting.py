import unittest

import numpy as np
import pandas as pd

from module3_demand_forecasting import metrics, prepare_daily_series, run


def sample_data(days=50):
    rows = []
    dates = pd.date_range("2024-01-01", periods=days)
    for store, multiplier in (("S1", 1), ("S2", 2)):
        for product, offset in (("P1", 0), ("P2", 5)):
            for index, date in enumerate(dates):
                rows.append({
                    "Date": date,
                    "Store_ID": store,
                    "Product_ID": product,
                    "Units_Sold": multiplier * (10 + offset + index % 7),
                    "Inventory_Level": 100,
                    "Price": 20 + offset,
                    "Discount_Pct": 5,
                    "Holiday_Promo_Flag": 0,
                    "Category": "Test",
                    "Region": "North",
                })
    return pd.DataFrame(rows)


class DemandForecastingTests(unittest.TestCase):
    def test_features_use_only_sales_before_prediction_date(self):
        daily, ready, _, _, _, _ = prepare_daily_series(sample_data())
        first = ready[(ready["Store_ID"] == "S1") & (ready["Product_ID"] == "P1")].iloc[0]
        original = daily[(daily["Store_ID"] == "S1") & (daily["Product_ID"] == "P1")]
        position = original.index.get_loc(first.name)
        self.assertEqual(first["lag_1"], original.iloc[position - 1]["Units_Sold"])
        self.assertEqual(first["ma_7"], original.iloc[position - 7:position]["Units_Sold"].mean())

    def test_run_returns_recursive_seven_day_forecasts_and_metrics(self):
        forecasts, evaluation = run(sample_data(), horizon=7, test_days=7)
        self.assertEqual(len(forecasts), 4 * 7)
        self.assertEqual(forecasts.groupby(["Store_ID", "Product_ID"]).size().min(), 7)
        self.assertTrue((forecasts["Predicted_Daily_Demand"] >= 0).all())
        self.assertTrue(np.isfinite(forecasts["Predicted_7_Day_Demand"]).all())
        self.assertIn("MAE", evaluation["RandomForest"])
        self.assertEqual(evaluation["test_days"], 7)

    def test_metrics_and_gap_validation(self):
        self.assertEqual(metrics([1, 1], [1, 1])["R2"], None)
        data = sample_data()
        data = data[~((data["Store_ID"] == "S1") & (data["Product_ID"] == "P1") &
                      (data["Date"] == pd.Timestamp("2024-01-10")))]
        with self.assertRaisesRegex(ValueError, "missing dates"):
            prepare_daily_series(data)


if __name__ == "__main__":
    unittest.main()
