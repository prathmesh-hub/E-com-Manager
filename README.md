# E-com-Manager
RetailIQ: an AI-powered decision-support system for retail promotions. Connects customer behaviour, inventory and demand to recommend what to promote, to whom, and at what discount. Includes customer segmentation (K-Means on RFM) and inventory risk analysis (stock cover, safety stock, reorder point).
# RetailIQ

AI-driven personalized promotion and inventory alignment planner.

Retailers often run promotions without checking four things together: what customers
want, whether stock is available, what the region demands, and whether the discount
still leaves a profit. RetailIQ connects customer behaviour, inventory, demand
forecasting and profitability to recommend:

- which product to promote
- which customer segment should get the offer
- what discount to consider
- where and when to run the promotion
- what risks the campaign carries

It is a decision-support tool: it recommends and explains, and people approve.

## Modules

| Module | Method | Status |
| --- | --- | --- |
| 1. Customer Intelligence | K-Means clustering on RFM features | Available |
| 2. Inventory Intelligence | Stock cover, safety stock, reorder point | Available |
| 3. Demand Forecasting | Random Forest Regressor | Planned |
| 4. Promotion Recommendation | Weighted scoring | Planned |
| 5. Profitability and Approval | Business rules and constraints | Planned |

### Module 1: Customer Intelligence
Builds Recency, Frequency and Monetary features from purchase history, scales them,
and groups customers with K-Means. Clusters are given business names (for example
Loyal High-Value, Bargain Hunters, Lapsed / At-Risk) after matching each cluster's
profile. The dataset has no customer-level rows, so the module can generate synthetic
transactions; replace them with real purchase data when available.

### Module 2: Inventory Intelligence
For each store and product, calculates stock cover, safety stock and reorder point,
and flags Stockout risk, Healthy or Overstock with a suggested action.
Supplier lead times are assumptions set in `config.py`.

## Getting started

    pip install -r requirements.txt

Place `unified_retail_dataset.csv` in the `data/` folder, then run:

    python module1_customer_intelligence.py
    python module2_inventory_intelligence.py

You can also pass a dataset path: `python module2_inventory_intelligence.py path/to/file.csv`

## Configuration
All thresholds and assumptions (cluster count, lead times, service level, cover limits)
are in `config.py`.

## Requirements
Python 3.9+, pandas, numpy, scikit-learn, scipy.

## Data
The dataset has 73,100 rows covering 5 stores and 20 products from 2022-01-01 to
2024-01-01. Customer-level data is synthetic.
