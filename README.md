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
| 3. Demand Forecasting | Random Forest Regressor | Available |
| 4. Promotion Recommendation | Weighted scoring | Available |
| 5. Profitability and Approval | Business rules and constraints | Available |

### Module 1: Customer Intelligence
Builds Recency, Frequency and Monetary features from purchase history, scales them,
and groups customers with K-Means. Clusters are given business names (for example
Loyal High-Value, Bargain Hunters, Lapsed / At-Risk) after matching each cluster's
profile. The unified dataset has no customer-level rows, so the module generates
synthetic demo transactions; they are not actual customer behavior.

### Module 2: Inventory Intelligence
For each store and product, calculates stock cover, safety stock and reorder point,
and flags Stockout risk, Healthy or Overstock with a suggested action.
Supplier lead times are assumptions set in `config.py`.

### Module 3: Demand Forecasting
Aggregates sales into daily product/store series and trains a Random Forest Regressor
using past-demand lags, moving averages, calendar features, and available price,
discount, promotion, product, store, category, region, and season information. Features
are shifted so each prediction uses past sales only. The final 30 days are held out
chronologically and reported with MAE, RMSE, and R² alongside naive and seasonal-naive
baselines.

After evaluation, the model is refit on all history and recursively predicts the next
7 days per product/store. Price, discount, promotion, and inventory snapshots are
carried forward from the latest observation; this assumes they remain unchanged and is
recorded in the metrics file. Since sales can be limited by stock, this is not a
stock-unconstrained estimate of latent demand. High/low indications compare average
forecast demand with the latest 28-day average.

### Module 4: Promotion Recommendation
Ranks product/store opportunities with the specified 0.35 customer relevance, 0.30
inventory suitability, 0.20 demand opportunity, and 0.15 profitability weights. The
dataset has no customer-level purchase links; its `Target_Segment` and `Segment_Affinity`
fields are treated as unverified scenario inputs, not as output from Module 1's
synthetic demo customers. Scores rank options and do not predict profit uplift.

### Module 5: Profitability and Campaign Approval
Checks the proposed discount against the maximum discount and minimum margin, verifies
the 7-day forecast fits available stock, and allocates the shared campaign budget in
recommendation-score order. Proposals that pass financial checks but exceed the
manager-approval discount threshold remain pending, not approved. Budget, discount,
margin, and approval thresholds are configurable in `config.py`.

## Getting started

    pip install -r requirements.txt

The project reads `unified_retail_dataset.csv` from the project root (or `data/`).
Run all five modules together with:

    python run_all.py

This writes the customer demo, inventory overview, demand forecasts, ranked promotion
opportunities, campaign decisions, and evaluation metrics under `outputs/`. Override
the demo campaign budget when running the integrated pipeline with
`python run_all.py --campaign-budget 25000`. You can also run Modules 1-3 individually:

    python module1_customer_intelligence.py
    python module2_inventory_intelligence.py path/to/file.csv
    python module3_demand_forecasting.py path/to/file.csv
    python run_all.py path/to/file.csv

## Configuration
All thresholds and assumptions (cluster count, lead times, service level, cover limits,
and forecast horizon/evaluation window) are in `config.py`.

## Requirements
Python 3.9+, pandas, numpy, scikit-learn, scipy.

## Data
The dataset has 73,100 rows covering 5 stores and 20 products from 2022-01-01 to
2024-01-01. Customer-level data is synthetic.
