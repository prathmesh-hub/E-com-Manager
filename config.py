"""RetailIQ - central configuration for data paths and module assumptions."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATASET_NAME = "unified_retail_dataset.csv"


def find_dataset(explicit=None):
    """Return the dataset path: an explicit path, else the first match in the usual places."""
    if explicit:
        return Path(explicit)
    for folder in (BASE_DIR / "data", BASE_DIR, BASE_DIR.parent, Path.cwd(), Path.home() / "Downloads"):
        if (folder / DATASET_NAME).exists():
            return folder / DATASET_NAME
    return BASE_DIR / "data" / DATASET_NAME   # default location reported in the error message


DATA_PATH = find_dataset()
OUTPUT_DIR = BASE_DIR / "outputs"
RANDOM_STATE = 42

# ---------------------------------------------------------------- Module 1
# The dataset has no customer-level history, so Module 1 can run on a synthetic
# transaction table. Replace generate_synthetic_transactions() with real data
# (columns: customer_id, purchase_date, amount) when available.
N_CUSTOMERS = 3000
N_CLUSTERS = 5          # matches the five segments in the retail dataset
K_RANGE_FOR_REPORT = range(3, 8)   # silhouette scores reported for these k

# Behaviour archetypes used only to generate synthetic customers.
# recency/span in days, n = number of purchases, basket = average spend.
SEGMENT_PROFILES = {
    "Loyal High-Value":    dict(share=0.25, recency=(1, 20),    span=(300, 700), n=(25, 60), basket=(60, 120)),
    "Bargain Hunters":     dict(share=0.24, recency=(3, 40),    span=(200, 700), n=(20, 50), basket=(15, 35)),
    "New Customers":       dict(share=0.15, recency=(1, 30),    span=(0, 60),    n=(1, 5),   basket=(25, 70)),
    "Occasional Shoppers": dict(share=0.18, recency=(45, 150),  span=(100, 500), n=(3, 8),   basket=(30, 70)),
    "Lapsed / At-Risk":    dict(share=0.18, recency=(150, 400), span=(50, 300),  n=(3, 12),  basket=(25, 60)),
}

# Standardised [recency, log-frequency, log-monetary, tenure] prototypes used to
# attach business names to K-Means cluster numbers (K-Means only gives numbers).
SEGMENT_PROTOTYPES = {
    "Loyal High-Value":    [-1.0, 1.5, 1.5, 1.0],
    "Bargain Hunters":     [-0.5, 1.0, 0.0, 0.5],
    "New Customers":       [-1.0, -1.2, -1.0, -1.5],
    "Occasional Shoppers": [0.5, -0.5, -0.3, 0.5],
    "Lapsed / At-Risk":    [1.5, -0.5, -0.5, 0.5],
}

# ---------------------------------------------------------------- Module 2
# Supplier lead time is NOT in the dataset: these are assumptions (days).
LEAD_TIME_DAYS = {"Groceries": 1, "Clothing": 2, "Electronics": 3, "Furniture": 3, "Toys": 2}
DEFAULT_LEAD_TIME_DAYS = 2
SERVICE_LEVEL_Z = 1.65      # about 95% service level
LOW_COVER_DAYS = 1.5        # below this -> stockout risk (same as dataset's "Low")
HIGH_COVER_DAYS = 3.0       # above this -> overstock (same as dataset's "High")
DEMAND_WINDOW_DAYS = 7      # window for average daily demand
VOLATILITY_WINDOW_DAYS = 28 # window for demand standard deviation

# ---------------------------------------------------------------- Module 3
FORECAST_HORIZON_DAYS = 7
FORECAST_TEST_DAYS = 30
FORECAST_RANDOM_STATE = RANDOM_STATE
FORECAST_HIGH_DEMAND_RATIO = 1.10
FORECAST_LOW_DEMAND_RATIO = 0.90

# ---------------------------------------------------------------- Modules 4 and 5
PROMOTION_SCORE_WEIGHTS = {
    "customer_relevance": 0.35,
    "inventory_suitability": 0.30,
    "demand_opportunity": 0.20,
    "profitability": 0.15,
}
PROMOTION_BASE_DISCOUNT_PCT = 5.0
PROMOTION_INVENTORY_DISCOUNT_FACTOR = 0.15
PROMOTION_DEMAND_DISCOUNT_FACTOR = 0.10
MAX_DISCOUNT_PCT = 30.0
MIN_PROFIT_MARGIN_PCT = 10.0
CAMPAIGN_BUDGET = 50000.0  # Demonstration assumption; set to the approved business budget.
MANAGER_APPROVAL_DISCOUNT_PCT = 15.0
