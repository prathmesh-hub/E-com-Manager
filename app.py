"""RetailIQ Streamlit Frontend - AI-Driven Personalized Promotion & Inventory Alignment Planner."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import config
import module1_customer_intelligence as m1
import module2_inventory_intelligence as m2
import module3_demand_forecasting as m3
import module4_promotion_recommendation as m4
import module5_profitability_approval as m5
import run_all


st.set_page_config(
    page_title="RetailIQ | Promotion & Inventory Planner",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.7rem; padding-bottom: 2.5rem; max-width: 1500px; }
    [data-testid="stSidebar"] { border-right: 1px solid #e8edf3; }
    [data-testid="stMetric"] {
        background: #ffffff; border: 1px solid #e8edf3; border-radius: 12px;
        padding: 1rem 1.1rem;
    }
    [data-testid="stMetricLabel"] p { color: #64748b; font-size: 0.88rem; }
    h1, h2, h3 { letter-spacing: -0.025em; }
    .hero-note {
        background: linear-gradient(110deg, #eff6ff, #f8fafc);
        border: 1px solid #dbeafe; border-radius: 14px;
        padding: 1rem 1.2rem; margin: 0.5rem 0 1.2rem;
    }
    .status-pill {
        display: inline-block; padding: 0.2rem 0.65rem; border-radius: 999px;
        font-size: 0.8rem; font-weight: 600;
    }
    .pill-ok { background-color: #dcfce7; color: #166534; }
    .pill-warn { background-color: #fef3c7; color: #92400e; }
    .pill-bad { background-color: #fee2e2; color: #991b1b; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def load_source_dataset(path_str: str) -> pd.DataFrame:
    return pd.read_csv(path_str)


@st.cache_data(show_spinner=False)
def load_saved_outputs(output_dir_str: str):
    out = Path(output_dir_str)
    required_files = [
        out / "customer_rfm_demo.csv",
        out / "customer_segments_demo.csv",
        out / "inventory_overview.csv",
        out / "demand_forecasts.csv",
        out / "promotion_recommendations.csv",
        out / "campaign_approvals.csv",
        out / "customer_segmentation_metrics.json",
        out / "inventory_metrics.json",
        out / "demand_forecast_metrics.json",
        out / "promotion_metrics.json",
        out / "approval_metrics.json",
    ]
    if not all(p.exists() for p in required_files):
        return None
    return {
        "customer_profiles": pd.read_csv(out / "customer_rfm_demo.csv"),
        "customer_segments": pd.read_csv(out / "customer_segments_demo.csv"),
        "inventory": pd.read_csv(out / "inventory_overview.csv"),
        "forecasts": pd.read_csv(out / "demand_forecasts.csv"),
        "recommendations": pd.read_csv(out / "promotion_recommendations.csv"),
        "approvals": pd.read_csv(out / "campaign_approvals.csv"),
        "customer_metrics": json.loads((out / "customer_segmentation_metrics.json").read_text(encoding="utf-8")),
        "inventory_metrics": json.loads((out / "inventory_metrics.json").read_text(encoding="utf-8")),
        "forecast_metrics": json.loads((out / "demand_forecast_metrics.json").read_text(encoding="utf-8")),
        "promotion_metrics": json.loads((out / "promotion_metrics.json").read_text(encoding="utf-8")),
        "approval_metrics": json.loads((out / "approval_metrics.json").read_text(encoding="utf-8")),
    }


@st.cache_data(show_spinner="Training Random Forest & computing 30-day holdout predictions...")
def compute_holdout_predictions(df_json_or_path: str, test_days: int, is_path: bool = True) -> pd.DataFrame:
    df = pd.read_csv(df_json_or_path) if is_path else pd.read_json(df_json_or_path)
    return m3.holdout_comparison(df, test_days=test_days)


@st.cache_data(show_spinner="Running Module 3 Random Forest demand forecasting...")
def run_module3_cached(path_str: str, horizon: int, test_days: int):
    df = pd.read_csv(path_str)
    return m3.run(df, horizon=horizon, test_days=test_days)


def run_full_pipeline_now(df: pd.DataFrame, campaign_budget: float, stock_check_mode: str):
    summary = run_all.run_modules(
        df,
        output_dir=config.OUTPUT_DIR,
        campaign_budget=campaign_budget,
        stock_check_mode=stock_check_mode,
    )
    load_saved_outputs.clear()
    return summary


def apply_global_filters(table: pd.DataFrame, regions, categories, stores) -> pd.DataFrame:
    filtered = table.copy()
    if regions and "Region" in filtered.columns:
        filtered = filtered[filtered["Region"].isin(regions)]
    if categories and "Category" in filtered.columns:
        filtered = filtered[filtered["Category"].isin(categories)]
    if stores and "Store_ID" in filtered.columns:
        filtered = filtered[filtered["Store_ID"].isin(stores)]
    return filtered


# ------------------------------------------------------------------ Sidebar
st.sidebar.title("RetailIQ")
st.sidebar.caption("Your retail action planner")

uploaded_dataset = st.sidebar.file_uploader(
    "Use your own sales data (optional)",
    type=["csv"],
    help="Upload a retail CSV to build recommendations from your store and product data.",
)

default_dataset_path = config.find_dataset()
if uploaded_dataset is not None:
    raw_df = pd.read_csv(uploaded_dataset)
    dataset_source_label = f"Uploaded: {uploaded_dataset.name}"
    dataset_path_str = None
else:
    if not default_dataset_path.exists():
        st.error(f"Dataset not found at {default_dataset_path}. Upload a CSV or place {config.DATASET_NAME} in the project root.")
        st.stop()
    dataset_path_str = str(default_dataset_path)
    raw_df = load_source_dataset(dataset_path_str)
    dataset_source_label = f"Local: {default_dataset_path.name}"

st.sidebar.info(
    f"**Data in use:** {dataset_source_label}\n\n"
    f"{raw_df['Store_ID'].nunique()} stores · {raw_df['Product_ID'].nunique()} products"
)

if st.sidebar.button("Refresh my recommendations", type="primary", width="stretch"):
    with st.spinner("Refreshing your retail plan..."):
        run_full_pipeline_now(raw_df, config.CAMPAIGN_BUDGET, "7d_on_hand")
    st.sidebar.success("Your retail plan is up to date.")

saved = load_saved_outputs(str(config.OUTPUT_DIR))
if saved is None or uploaded_dataset is not None:
    if "live_results" not in st.session_state or uploaded_dataset is not None:
        with st.spinner("Running all 5 modules for the first time..."):
            run_full_pipeline_now(raw_df, config.CAMPAIGN_BUDGET, "7d_on_hand")
            saved = load_saved_outputs(str(config.OUTPUT_DIR))

customer_profiles = saved["customer_profiles"]
customer_segments = saved["customer_segments"]
inventory_df = saved["inventory"]
forecasts_df = saved["forecasts"]
recommendations_df = saved["recommendations"]
approvals_df = saved["approvals"]
customer_metrics = saved["customer_metrics"]
inventory_metrics = saved["inventory_metrics"]
forecast_metrics = saved["forecast_metrics"]
promotion_metrics = saved["promotion_metrics"]
approval_metrics = saved["approval_metrics"]

st.sidebar.markdown("---")
st.sidebar.subheader("Focus your view")
all_regions = sorted(raw_df["Region"].dropna().unique().tolist()) if "Region" in raw_df.columns else []
all_categories = sorted(raw_df["Category"].dropna().unique().tolist()) if "Category" in raw_df.columns else []
all_stores = sorted(raw_df["Store_ID"].dropna().unique().tolist()) if "Store_ID" in raw_df.columns else []

selected_regions = st.sidebar.multiselect("Regions", all_regions, default=all_regions)
selected_categories = st.sidebar.multiselect("Product categories", all_categories, default=all_categories)
selected_stores = st.sidebar.multiselect("Stores", all_stores, default=all_stores)

st.sidebar.markdown("---")
st.sidebar.markdown(
    '<span class="status-pill pill-ok">Your planning tools are ready</span>',
    unsafe_allow_html=True,
)


# ------------------------------------------------------------------ Header & Tabs
st.title("Make your next retail move with confidence")
st.markdown(
    '<div class="hero-note"><strong>One clear view of what to promote, where stock needs attention, '
    'and which campaigns are ready for review.</strong><br>'
    'Use the overview to spot priorities, then open a section for details. Recommendations support your '
    'decisions; your team stays in control of approvals.</div>',
    unsafe_allow_html=True,
)

tabs = st.tabs([
    "Overview",
    "Customers",
    "Stock",
    "Sales outlook",
    "Promotion ideas",
    "Campaign review",
])


# ================================================================== TAB 0: OVERVIEW
with tabs[0]:
    st.subheader("Your business at a glance")
    st.caption("Start here for the items most likely to need attention.")

    rf_m = forecast_metrics.get("RandomForest", {})
    naive_m = forecast_metrics.get("Naive_Lag_1", {})
    health_rows = [
        {
            "Module": "Module 1: Customer Intelligence",
            "Algorithm / Method": customer_metrics.get("algorithm", "KMeans (RFM)"),
            "Status": "Running & Verified",
            "Accuracy / Validation Metrics": (
                f"Silhouette = {customer_metrics.get('silhouette_score', 'N/A')} (k={customer_metrics.get('selected_k', 5)}) | "
                f"Archetype Agreement = {customer_metrics.get('archetype_agreement_pct', 'N/A')}% | "
                f"Davies-Bouldin = {customer_metrics.get('davies_bouldin_score', 'N/A')}"
            ),
            "Output Records": f"{len(customer_profiles):,} customers -> {len(customer_segments)} segments",
        },
        {
            "Module": "Module 2: Inventory Intelligence",
            "Algorithm / Method": inventory_metrics.get("method", "Stock Cover + Safety Stock + ROP"),
            "Status": "Running & Verified",
            "Accuracy / Validation Metrics": (
                f"Status Match vs Dataset = {inventory_metrics.get('dataset_stock_status_agreement_pct', 'N/A')}% | "
                f"Cover MAE = {inventory_metrics.get('days_of_cover_mae', 'N/A')} days | "
                f"Reorder Alerts = {inventory_metrics.get('reorder_needed_count', 0)}"
            ),
            "Output Records": f"{len(inventory_df)} store-product SKUs",
        },
        {
            "Module": "Module 3: Demand Forecasting",
            "Algorithm / Method": forecast_metrics.get("algorithm", "RandomForestRegressor"),
            "Status": "Running & Verified",
            "Accuracy / Validation Metrics": (
                f"MAE = {rf_m.get('MAE', 0):.2f} (vs Naive {naive_m.get('MAE', 0):.2f}, "
                f"-{forecast_metrics.get('MAE_Improvement_vs_Naive_Pct', 0):.1f}%) | "
                f"RMSE = {rf_m.get('RMSE', 0):.2f} | R² = {rf_m.get('R2', 0):.3f} | "
                f"100-WAPE = {rf_m.get('Accuracy_Pct', 0):.1f}%"
            ),
            "Output Records": f"{len(forecasts_df)} daily forecast rows (7-day horizon)",
        },
        {
            "Module": "Module 4: Promotion Recommendation",
            "Algorithm / Method": promotion_metrics.get("method", "Weighted Scoring"),
            "Status": "Running & Verified",
            "Accuracy / Validation Metrics": (
                f"Mean Score = {promotion_metrics.get('mean_recommendation_score', 0):.2f}/100 | "
                f"Top Score = {promotion_metrics.get('top_recommendation_score', 0):.2f} | "
                f"Overstock Mean ({promotion_metrics.get('mean_score_by_inventory_status', {}).get('Overstock', 0):.1f}) > "
                f"Stockout ({promotion_metrics.get('mean_score_by_inventory_status', {}).get('Stockout risk', 0):.1f})"
            ),
            "Output Records": f"{len(recommendations_df)} ranked proposals",
        },
        {
            "Module": "Module 5: Profitability & Approval",
            "Algorithm / Method": approval_metrics.get("method", "Business Rules + Constraints"),
            "Status": "Running & Verified",
            "Accuracy / Validation Metrics": (
                f"Avg Margin = {approval_metrics.get('avg_profit_margin_pct', 0):.2f}% | "
                f"CLI Strict Mode: {approval_metrics.get('approved_count', 0)} Approved / "
                f"{approval_metrics.get('rejected_count', 0)} Rejected (see Tab 5 for replenishment modes)"
            ),
            "Output Records": f"{len(approvals_df)} audited campaigns",
        },
    ]
    with st.expander("How these recommendations are checked"):
        st.caption("Technical validation details for the planning tools.")
        st.dataframe(pd.DataFrame(health_rows), width="stretch", hide_index=True)

    filtered_inv = apply_global_filters(inventory_df, selected_regions, selected_categories, selected_stores)
    filtered_rec = apply_global_filters(recommendations_df, selected_regions, selected_categories, selected_stores)
    filtered_approvals = apply_global_filters(approvals_df, selected_regions, selected_categories, selected_stores)

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Products and stores reviewed", f"{len(filtered_inv):,}")
    k2.metric("Need a stock check", f"{int((filtered_inv['Inventory_Status'] == 'Stockout risk').sum()):,}")
    k3.metric("Extra stock to work through", f"{int((filtered_inv['Inventory_Status'] == 'Overstock').sum()):,}")
    k4.metric(
        "Campaigns awaiting your review",
        f"{int((filtered_approvals['Campaign_Status'] == 'Pending Manager Approval').sum()):,}",
    )
    k5.metric("Campaigns ready to run", f"{int((filtered_approvals['Campaign_Status'] == 'Approved').sum()):,}")

    st.subheader("Promotion opportunities to consider")
    if not filtered_rec.empty:
        readiness_cols = [
            "Store_ID", "Product_ID", "Region", "Category", "Target_Customer_Segment",
            "Current_Stock", "Avg_Daily_Demand", "Inventory_Status",
            "Predicted_7_Day_Demand", "Suggested_Discount_Pct", "Recommendation_Reason",
        ]
        avail_cols = [c for c in readiness_cols if c in filtered_rec.columns]
        display_names = {
            "Store_ID": "Store", "Product_ID": "Product", "Region": "Region",
            "Category": "Category", "Target_Customer_Segment": "Suggested audience",
            "Current_Stock": "Stock on hand", "Avg_Daily_Demand": "Typical daily sales",
            "Inventory_Status": "Stock position", "Predicted_7_Day_Demand": "Expected sales (7 days)",
            "Suggested_Discount_Pct": "Suggested offer (%)", "Recommendation_Reason": "Why it stands out",
        }
        top_opportunities = filtered_rec.sort_values("Recommendation_Score", ascending=False)
        st.dataframe(
            top_opportunities[avail_cols].head(10).rename(columns=display_names),
            width="stretch",
            hide_index=True,
        )
        st.caption("These are ranked opportunities, not guaranteed sales or profit outcomes.")
    else:
        st.warning("No promotion opportunities match the current filters.")


# ================================================================== TAB 1: MODULE 1
with tabs[1]:
    st.subheader("Who are your customers?")
    st.caption("Explore customer groups and their contribution to sales.")
    st.info(
        "**Demo data note:** Your sales file does not include customer-level purchase histories, so the default "
        "customer groups are generated sample data—not your actual customers. Upload customer transactions "
        "to explore your own audience."
    )

    c1, c2, c3 = st.columns([1, 1, 2])
    with c1:
        k_clusters = st.slider("Customer groups to compare", min_value=3, max_value=7, value=config.N_CLUSTERS)
    with c2:
        n_synth = st.number_input("Sample customer profiles", min_value=200, max_value=10000, value=config.N_CUSTOMERS, step=250)
    with c3:
        cust_upload = st.file_uploader("Upload customer purchase history (optional)", type=["csv"], key="cust_csv")

    snapshot_date = pd.to_datetime(raw_df["Date"]).max().normalize() + pd.Timedelta(days=1)
    if cust_upload is not None:
        tx_df = pd.read_csv(cust_upload)
        tx_df["purchase_date"] = pd.to_datetime(tx_df["purchase_date"])
        truth_series = None
    else:
        tx_df, truth_series = m1.generate_synthetic_transactions(snapshot_date, n_customers=int(n_synth))

    rfm_live, seg_live = m1.run(tx_df, snapshot_date, n_clusters=k_clusters)
    m1_eval = m1.evaluate_clustering(rfm_live, truth=truth_series)

    m1c1, m1c2, m1c3, m1c4 = st.columns(4)
    m1c1.metric("How distinct the groups are", f"{m1_eval['silhouette_score']:.3f}")
    m1c2.metric(
        "Archetype Agreement",
        f"{m1_eval['archetype_agreement_pct']:.1f}%" if "archetype_agreement_pct" in m1_eval else "Custom CSV",
        "vs Synthetic Ground Truth" if "archetype_agreement_pct" in m1_eval else "No ground-truth labels",
    )
    m1c3.metric("Davies-Bouldin Index", f"{m1_eval['davies_bouldin_score']:.3f}", "Lower is better")
    m1c4.metric("Calinski-Harabasz", f"{m1_eval['calinski_harabasz_score']:,.1f}", "Higher is better")

    col_left, col_right = st.columns(2)
    with col_left:
        sil_df = pd.DataFrame(
            [{"k": int(k), "Silhouette_Score": v} for k, v in m1_eval["silhouette_by_k"].items()]
        )
        fig_sil = px.line(
            sil_df, x="k", y="Silhouette_Score", markers=True,
            title="Cluster Quality: Silhouette Score Across k = 3..7",
        )
        fig_sil.add_vline(x=k_clusters, line_dash="dash", line_color="red")
        st.plotly_chart(fig_sil, width="stretch")

    with col_right:
        share_melt = seg_live.melt(
            id_vars="segment", value_vars=["customer_share", "revenue_share"],
            var_name="Metric", value_name="Share",
        )
        fig_share = px.bar(
            share_melt, x="segment", y="Share", color="Metric", barmode="group",
            title="Customer Share vs Revenue Share by Segment",
        )
        st.plotly_chart(fig_share, width="stretch")

    st.markdown("**Segment Summary (Used for Promotion Targeting & Value Indexing)**")
    st.dataframe(seg_live, width="stretch", hide_index=True)

    col_3d, col_aff = st.columns([3, 2])
    with col_3d:
        sample_rfm = rfm_live.sample(min(1000, len(rfm_live)), random_state=config.RANDOM_STATE)
        fig_3d = px.scatter_3d(
            sample_rfm, x="recency_days", y="frequency", z="monetary",
            color="segment", title="3D RFM Customer Clusters (Sample of 1,000 Customers)",
            opacity=0.75,
        )
        fig_3d.update_layout(height=450)
        st.plotly_chart(fig_3d, width="stretch")

    with col_aff:
        if {"Target_Segment", "Category", "Segment_Affinity"}.issubset(raw_df.columns):
            aff_table = (
                raw_df.groupby(["Target_Segment", "Category"], as_index=False)["Segment_Affinity"]
                .mean()
                .round(2)
                .sort_values("Segment_Affinity", ascending=False)
            )
            st.markdown("**Observed Segment ↔ Category Affinity (from Retail Catalog)**")
            st.dataframe(aff_table, width="stretch", hide_index=True)


# ================================================================== TAB 2: MODULE 2
with tabs[2]:
    st.subheader("Is your stock in the right place?")
    st.caption("Find products that may run short, are in a healthy range, or could benefit from a promotion.")
    with st.expander("How stock risk is estimated"):
        st.latex(r"\text{Days of Stock} = \frac{\text{Available Stock}}{\text{Average Daily Sales}}, \quad \text{Reorder Point} = (\text{Daily Sales} \times \text{Supplier Lead Time}) + \text{Safety Stock}")

    ic1, ic2, ic3 = st.columns(3)
    with ic1:
        svc_label = st.selectbox(
            "How much buffer would you like to keep?",
            ["95% (Z = 1.65)", "90% (Z = 1.28)", "99% (Z = 2.33)"],
            index=0,
        )
        z_map = {"95% (Z = 1.65)": 1.65, "90% (Z = 1.28)": 1.28, "99% (Z = 2.33)": 2.33}
        z_val = z_map[svc_label]
    with ic2:
        low_cover = st.slider("Flag stock below this many days", 0.5, 3.0, float(config.LOW_COVER_DAYS), 0.1)
    with ic3:
        high_cover = st.slider("Flag excess stock above this many days", 2.0, 10.0, float(config.HIGH_COVER_DAYS), 0.5)

    inv_live = m2.run(
        raw_df[run_all.INVENTORY_COLUMNS],
        service_level_z=z_val,
        low_cover_days=low_cover,
        high_cover_days=high_cover,
    )
    inv_eval = m2.evaluate(inv_live, source_df=raw_df)
    inv_filtered = apply_global_filters(inv_live, selected_regions, selected_categories, selected_stores)

    im1, im2, im3, im4, im5 = st.columns(5)
    im1.metric("Match with listed stock status", f"{inv_eval.get('dataset_stock_status_agreement_pct', 0):.1f}%")
    im2.metric("Average stock estimate difference", f"{inv_eval.get('days_of_cover_mae', 0):.2f} days")
    im3.metric("Need a stock check", f"{int((inv_filtered['Inventory_Status'] == 'Stockout risk').sum()):,}")
    im4.metric("In a healthy range", f"{int((inv_filtered['Inventory_Status'] == 'Healthy').sum()):,}")
    im5.metric("Could have extra stock", f"{int((inv_filtered['Inventory_Status'] == 'Overstock').sum()):,}")

    ch_l, ch_r = st.columns(2)
    with ch_l:
        status_counts = inv_filtered["Inventory_Status"].value_counts().reset_index()
        status_counts.columns = ["Inventory_Status", "Count"]
        fig_inv_pie = px.pie(
            status_counts, names="Inventory_Status", values="Count", hole=0.45,
            color="Inventory_Status",
            color_discrete_map={"Healthy": "#22c55e", "Overstock": "#3b82f6", "Stockout risk": "#ef4444"},
            title="Your stock positions",
        )
        st.plotly_chart(fig_inv_pie, width="stretch")

    with ch_r:
        top_inv = inv_filtered.sort_values("Stock_Cover_Days", ascending=False).head(20)
        top_inv = top_inv.assign(SKU=top_inv["Store_ID"] + "-" + top_inv["Product_ID"])
        fig_rop = go.Figure()
        fig_rop.add_bar(x=top_inv["SKU"], y=top_inv["Current_Stock"], name="Current Stock")
        fig_rop.add_scatter(x=top_inv["SKU"], y=top_inv["Reorder_Point"], mode="markers+lines", name="Reorder Point (ROP)")
        fig_rop.update_layout(title="Current stock compared with reorder point", xaxis_tickangle=-45)
        st.plotly_chart(fig_rop, width="stretch")

    with st.expander("Check stock for one product", expanded=False):
        sc1, sc2, sc3, sc4 = st.columns(4)
        s_stock = sc1.number_input("Units currently available", 0, 5000, 100)
        s_demand = sc2.number_input("Typical units sold per day", 0.1, 1000.0, 10.0)
        s_std = sc3.number_input("Daily sales variation (units)", 0.0, 500.0, 4.0)
        s_lt = sc4.number_input("Supplier delivery time (days)", 1, 30, 2)
        calc_cover = m2.stock_cover(s_stock, s_demand)
        calc_ss = m2.safety_stock(s_std, s_lt, z=z_val)
        calc_rop = m2.reorder_point(s_demand, s_lt, calc_ss)
        calc_status = "Stockout risk" if calc_cover < low_cover else ("Overstock" if calc_cover > high_cover else "Healthy")
        st.success(
            f"**Stock Cover**: {calc_cover:.2f} days | **Safety Stock**: {calc_ss:.1f} units | "
            f"**Reorder Point (ROP)**: {calc_rop:.1f} units | **Status**: {calc_status} | "
            f"**Reorder Needed**: {'Yes' if s_stock <= calc_rop else 'No'}"
        )

    status_filter = st.multiselect(
        "Filter Inventory Status",
        ["Stockout risk", "Healthy", "Overstock"],
        default=["Stockout risk", "Healthy", "Overstock"],
    )
    inv_table = inv_filtered[inv_filtered["Inventory_Status"].isin(status_filter)]
    st.dataframe(inv_table, width="stretch", hide_index=True)
    st.download_button(
        "Download Inventory Overview CSV",
        inv_table.to_csv(index=False).encode("utf-8"),
        file_name="inventory_overview_filtered.csv",
        mime="text/csv",
    )


# ================================================================== TAB 3: MODULE 3
with tabs[3]:
    st.subheader("What could sales look like next week?")
    st.caption(
        "Use this outlook to plan stock and promotions. It assumes current prices, discounts, promotions, "
        "and inventory conditions continue; actual sales may differ."
    )

    rf_metrics = forecast_metrics.get("RandomForest", {})
    n1_metrics = forecast_metrics.get("Naive_Lag_1", {})
    n7_metrics = forecast_metrics.get("Seasonal_Naive_Lag_7", {})

    forecast_view = apply_global_filters(
        forecasts_df.drop_duplicates(["Store_ID", "Product_ID"]),
        selected_regions,
        selected_categories,
        selected_stores,
    )
    expected_units = forecast_view["Predicted_7_Day_Demand"].sum() if not forecast_view.empty else 0
    indication = forecast_view["Demand_Indication"].astype(str).str.lower() if not forecast_view.empty else pd.Series(dtype=str)
    fm1, fm2, fm3 = st.columns(3)
    fm1.metric("Expected sales across the next 7 days", f"{expected_units:,.0f} units")
    fm2.metric("Products with rising demand", f"{int(indication.str.contains('high').sum()):,}")
    fm3.metric("Products with softer demand", f"{int(indication.str.contains('low').sum()):,}")

    bench_df = pd.DataFrame([
        {"Model": "Random Forest Regressor", **rf_metrics},
        {"Model": "Naive Baseline (Lag-1)", **n1_metrics},
        {"Model": "Seasonal Naive (Lag-7)", **n7_metrics},
    ])
    with st.expander("Forecast reliability (technical details)"):
        st.caption(
            f"The forecast was checked against the most recent {forecast_metrics.get('test_days', 30)} days "
            f"of sales data ({forecast_metrics.get('test_start', '')} to {forecast_metrics.get('test_end', '')})."
        )
        bc1, bc2 = st.columns([1, 1])
        with bc1:
            st.markdown("**Forecast compared with simple alternatives**")
            st.dataframe(bench_df, width="stretch", hide_index=True)
            bench_melt = bench_df.melt(id_vars="Model", value_vars=["MAE", "RMSE"], var_name="Metric", value_name="Error")
            fig_bench = px.bar(bench_melt, x="Model", y="Error", color="Metric", barmode="group", title="Forecast error (lower is better)")
            st.plotly_chart(fig_bench, width="stretch")

        with bc2:
            imp_list = forecast_metrics.get("top_feature_importances", [])
            if imp_list:
                imp_df = pd.DataFrame(imp_list).sort_values("importance", ascending=True)
                fig_imp = px.bar(
                    imp_df, x="importance", y="feature", orientation="h",
                    title="Factors that influenced the forecast",
                )
                st.plotly_chart(fig_imp, width="stretch")

    st.markdown("---")
    st.markdown("**Explore one store and product**")
    fc_col1, fc_col2, fc_col3 = st.columns([1, 1, 2])
    fc_stores = sorted(forecasts_df["Store_ID"].unique().tolist())
    fc_products = sorted(forecasts_df["Product_ID"].unique().tolist())
    sel_store = fc_col1.selectbox("Choose a store", fc_stores, key="m3_store")
    sel_prod = fc_col2.selectbox("Choose a product", fc_products, key="m3_prod")

    show_holdout = fc_col3.checkbox("Show how the forecast compared with past sales", value=True)
    if show_holdout:
        if dataset_path_str is not None:
            holdout_df = compute_holdout_predictions(dataset_path_str, int(forecast_metrics.get("test_days", 30)), True)
        else:
            holdout_df = compute_holdout_predictions(raw_df.to_json(), int(forecast_metrics.get("test_days", 30)), False)
        sub_hold = holdout_df[(holdout_df["Store_ID"] == sel_store) & (holdout_df["Product_ID"] == sel_prod)]
        if not sub_hold.empty:
            sku_metrics = m3.metrics(sub_hold["Units_Sold"], sub_hold["Predicted_Units"])
            st.caption(
                f"Selected SKU Holdout ({sel_store} / {sel_prod}): "
                f"MAE = **{sku_metrics['MAE']:.2f}**, RMSE = **{sku_metrics['RMSE']:.2f}**, "
                f"Accuracy (100 - WAPE) = **{sku_metrics['Accuracy_Pct']:.1f}%**"
            )
            fig_hold = go.Figure()
            fig_hold.add_scatter(x=sub_hold["Date"], y=sub_hold["Units_Sold"], mode="lines+markers", name="Actual Units Sold")
            fig_hold.add_scatter(x=sub_hold["Date"], y=sub_hold["Predicted_Units"], mode="lines+markers", name="RF Predicted Units")
            fig_hold.update_layout(title=f"30-Day Holdout Actual vs Predicted — {sel_store} / {sel_prod}", yaxis_title="Units")
            st.plotly_chart(fig_hold, width="stretch")

    sub_fc = forecasts_df[(forecasts_df["Store_ID"] == sel_store) & (forecasts_df["Product_ID"] == sel_prod)].copy()
    if not sub_fc.empty:
        hist_28 = raw_df[(raw_df["Store_ID"] == sel_store) & (raw_df["Product_ID"] == sel_prod)].sort_values("Date").tail(28)
        recent_avg = float(hist_28["Units_Sold"].mean()) if not hist_28.empty else 0.0
        fig_fut = px.bar(
            sub_fc, x="Date", y="Predicted_Daily_Demand",
            title=f"Next 7-Day Forecast — {sel_store} / {sel_prod} (7-Day Total: {sub_fc['Predicted_7_Day_Demand'].iloc[0]:.1f} units | Indication: {sub_fc['Demand_Indication'].iloc[0]})",
        )
        fig_fut.add_hline(y=recent_avg, line_dash="dash", line_color="orange", annotation_text=f"28-Day Avg ({recent_avg:.1f})")
        st.plotly_chart(fig_fut, width="stretch")

    st.info(forecast_metrics.get("future_context_assumption", ""))
    st.dataframe(
        forecasts_df.drop_duplicates(["Store_ID", "Product_ID"])[
            ["Store_ID", "Product_ID", "Predicted_7_Day_Demand", "Demand_Indication"]
        ],
        width="stretch",
        hide_index=True,
    )


# ================================================================== TAB 4: MODULE 4
with tabs[4]:
    st.subheader("Which promotions are worth considering?")
    st.caption("Compare opportunities using customer fit, stock position, demand, and potential margin.")
    with st.expander("How opportunities are ranked"):
        st.latex(r"\text{Opportunity score} = \text{Customer fit} + \text{Stock suitability} + \text{Demand opportunity} + \text{Profitability}")

    wc1, wc2, wc3, wc4 = st.columns(4)
    w_c = wc1.slider("Importance of customer fit", 0.0, 1.0, 0.35, 0.05)
    w_i = wc2.slider("Importance of stock position", 0.0, 1.0, 0.30, 0.05)
    w_d = wc3.slider("Importance of sales opportunity", 0.0, 1.0, 0.20, 0.05)
    w_p = wc4.slider("Importance of profitability", 0.0, 1.0, 0.15, 0.05)

    w_sum = w_c + w_i + w_d + w_p
    if w_sum <= 0:
        st.error("At least one weight must be greater than zero.")
        st.stop()
    norm_weights = {
        "customer_relevance": w_c / w_sum,
        "inventory_suitability": w_i / w_sum,
        "demand_opportunity": w_d / w_sum,
        "profitability": w_p / w_sum,
    }
    st.caption(
        f"Current priorities — customer fit: **{norm_weights['customer_relevance']:.0%}** · "
        f"stock: **{norm_weights['inventory_suitability']:.0%}** · "
        f"demand: **{norm_weights['demand_opportunity']:.0%}** · "
        f"profitability: **{norm_weights['profitability']:.0%}**"
    )

    rec_live = m4.run(raw_df, inventory_df, forecasts_df, weights=norm_weights)
    rec_eval = m4.evaluate(rec_live)
    rec_filtered = apply_global_filters(rec_live, selected_regions, selected_categories, selected_stores)

    rm1, rm2, rm3, rm4 = st.columns(4)
    rm1.metric("Ranked Opportunities", f"{len(rec_filtered)}")
    rm2.metric("Mean Recommendation Score", f"{rec_filtered['Recommendation_Score'].mean():.2f}" if not rec_filtered.empty else "0")
    rm3.metric("Top Score", f"{rec_filtered['Recommendation_Score'].max():.2f}" if not rec_filtered.empty else "0")
    rm4.metric("Avg Suggested Discount", f"{rec_filtered['Suggested_Discount_Pct'].mean():.1f}%" if not rec_filtered.empty else "0%")

    if not rec_filtered.empty:
        rc1, rc2 = st.columns(2)
        with rc1:
            top15 = rec_filtered.head(15).copy()
            top15["SKU"] = top15["Store_ID"] + "-" + top15["Product_ID"]
            top15["C_contrib"] = top15["Customer_Relevance_Score"] * norm_weights["customer_relevance"]
            top15["I_contrib"] = top15["Inventory_Suitability_Score"] * norm_weights["inventory_suitability"]
            top15["D_contrib"] = top15["Demand_Opportunity_Score"] * norm_weights["demand_opportunity"]
            top15["P_contrib"] = top15["Profitability_Score"] * norm_weights["profitability"]
            melted = top15.melt(
                id_vars="SKU",
                value_vars=["C_contrib", "I_contrib", "D_contrib", "P_contrib"],
                var_name="Factor",
                value_name="Contribution",
            )
            fig_stack = px.bar(
                melted, x="SKU", y="Contribution", color="Factor",
                title="What makes these opportunities stand out?",
            )
            fig_stack.update_layout(xaxis_tickangle=-45)
            st.plotly_chart(fig_stack, width="stretch")

        with rc2:
            fig_scat = px.scatter(
                rec_filtered,
                x="Suggested_Discount_Pct",
                y="Recommendation_Score",
                color="Inventory_Status",
                size="Profitability_Score",
                hover_data=["Store_ID", "Product_ID", "Target_Customer_Segment", "Demand_Indication"],
                title="Suggested offer and opportunity strength",
            )
            st.plotly_chart(fig_scat, width="stretch")

        display_rec_cols = [
            "Store_ID", "Product_ID", "Region", "Category", "Target_Customer_Segment",
            "Inventory_Status", "Demand_Indication", "Suggested_Discount_Pct",
            "Recommendation_Score",
            "Recommendation_Reason",
        ]
        avail_rec = [c for c in display_rec_cols if c in rec_filtered.columns]
        st.dataframe(
            rec_filtered[avail_rec].rename(columns={
                "Store_ID": "Store", "Product_ID": "Product",
                "Target_Customer_Segment": "Suggested audience",
                "Inventory_Status": "Stock position", "Demand_Indication": "Sales outlook",
                "Suggested_Discount_Pct": "Suggested offer (%)",
                "Recommendation_Score": "Opportunity strength",
                "Recommendation_Reason": "Why it stands out",
            }),
            width="stretch",
            hide_index=True,
        )


# ================================================================== TAB 5: MODULE 5
with tabs[5]:
    st.subheader("Review campaigns before they go live")
    st.markdown(
        "Check the offer against your budget, margin, and available stock. Strong promotion ideas still need "
        "to pass these checks before they can be approved."
    )

    ac1, ac2, ac3, ac4, ac5 = st.columns([1.4, 1, 1, 1, 1])
    stock_mode_label = ac1.selectbox(
        "How should stock availability be checked?",
        [
            "Daily Stock Cover (1-Day vs Snapshot)",
            "7-Day Stock + Scheduled Replenishment",
            "Strict 7-Day On-Hand Stock (CLI Default)",
        ],
        index=0,
    )
    stock_mode_map = {
        "Daily Stock Cover (1-Day vs Snapshot)": "daily_cover",
        "7-Day Stock + Scheduled Replenishment": "with_replenishment",
        "Strict 7-Day On-Hand Stock (CLI Default)": "7d_on_hand",
    }
    chosen_stock_mode = stock_mode_map[stock_mode_label]
    budget_val = ac2.number_input("Total campaign budget ($)", 1000.0, 500000.0, float(config.CAMPAIGN_BUDGET), 5000.0)
    max_disc_val = ac3.slider("Maximum offer (%)", 5.0, 50.0, float(config.MAX_DISCOUNT_PCT), 1.0)
    min_margin_val = ac4.slider("Minimum profit margin (%)", 0.0, 40.0, float(config.MIN_PROFIT_MARGIN_PCT), 1.0)
    mgr_thresh_val = ac5.slider("Send for review above (%)", 5.0, 40.0, float(config.MANAGER_APPROVAL_DISCOUNT_PCT), 1.0)

    # Use live recommendations from Tab 4 so weight tweaks flow directly into Module 5
    approvals_live = m5.approve_campaigns(
        rec_live,
        campaign_budget=budget_val,
        max_discount_pct=max_disc_val,
        minimum_margin_pct=min_margin_val,
        manager_approval_discount_pct=mgr_thresh_val,
        stock_check_mode=chosen_stock_mode,
    )

    if "manager_overrides" not in st.session_state:
        st.session_state.manager_overrides = {}

    # Apply interactive manager approval overrides for Pending Manager Approval rows
    effective_approvals = approvals_live.copy()
    for idx, r in effective_approvals.iterrows():
        key = f"{r['Store_ID']}__{r['Product_ID']}"
        if r["Campaign_Status"] == "Pending Manager Approval" and key in st.session_state.manager_overrides:
            decision = st.session_state.manager_overrides[key]
            if decision == "Approve":
                effective_approvals.at[idx, "Campaign_Status"] = "Approved"
                effective_approvals.at[idx, "Approved"] = True
                effective_approvals.at[idx, "Approval_Reason"] = "Approved by manager in interactive review workflow."
            elif decision == "Reject":
                effective_approvals.at[idx, "Campaign_Status"] = "Rejected"
                effective_approvals.at[idx, "Approved"] = False
                effective_approvals.at[idx, "Final_Recommended_Discount_Pct"] = 0.0
                effective_approvals.at[idx, "Approval_Reason"] = "Rejected by manager in interactive review workflow."

    app_eval = m5.evaluate(effective_approvals, campaign_budget=budget_val)
    app_filtered = apply_global_filters(effective_approvals, selected_regions, selected_categories, selected_stores)

    am1, am2, am3, am4, am5 = st.columns(5)
    am1.metric("Approved to run", f"{app_eval.get('approved_count', 0):,}")
    am2.metric("Waiting for your review", f"{app_eval.get('pending_manager_approval_count', 0):,}")
    am3.metric("Did not pass checks", f"{app_eval.get('rejected_count', 0):,}")
    am4.metric("Budget allocated", f"${app_eval.get('budget_used', 0):,.2f}", f"${app_eval.get('budget_remaining', 0):,.2f} remaining")
    am5.metric("Estimated profit from passing campaigns", f"${app_eval.get('estimated_profit_passed', 0):,.2f}")

    # Interactive Manager Approval Workflow
    pending_rows = app_filtered[app_filtered["Campaign_Status"] == "Pending Manager Approval"]
    with st.expander(f"Your review queue ({len(pending_rows)} campaigns)", expanded=len(pending_rows) > 0):
        if pending_rows.empty:
            st.caption("There are no campaigns waiting for your review with the current filters and settings.")
        else:
            st.caption("Review the details, then choose whether to approve or reject this campaign.")
            pending_options = [f"{r['Store_ID']} | {r['Product_ID']} (Score {r['Recommendation_Score']}, Disc {r['Suggested_Discount_Pct']:.1f}%, Margin {r['Profit_Margin_Pct']:.1f}%)" for _, r in pending_rows.iterrows()]
            chosen_label = st.selectbox("Campaign to review", pending_options)
            chosen_row = pending_rows.iloc[pending_options.index(chosen_label)]
            chosen_key = f"{chosen_row['Store_ID']}__{chosen_row['Product_ID']}"
            wb1, wb2, wb3 = st.columns([1, 1, 2])
            if wb1.button("Approve this campaign", type="primary"):
                st.session_state.manager_overrides[chosen_key] = "Approve"
                st.rerun()
            if wb2.button("Reject this campaign"):
                st.session_state.manager_overrides[chosen_key] = "Reject"
                st.rerun()
            if wb3.button("Reset review decisions"):
                st.session_state.manager_overrides = {}
                st.rerun()

    # Charts
    ap_c1, ap_c2 = st.columns(2)
    with ap_c1:
        st_counts = app_filtered["Campaign_Status"].value_counts().reset_index()
        st_counts.columns = ["Campaign_Status", "Count"]
        fig_app_st = px.bar(
            st_counts, x="Campaign_Status", y="Count", color="Campaign_Status",
            color_discrete_map={"Approved": "#22c55e", "Pending Manager Approval": "#f59e0b", "Rejected": "#ef4444"},
            title="Campaign review outcomes",
        )
        st.plotly_chart(fig_app_st, width="stretch")

    with ap_c2:
        rej_df = app_filtered[app_filtered["Campaign_Status"] == "Rejected"]
        if not rej_df.empty:
            reason_counts = rej_df["Approval_Reason"].value_counts().head(8).reset_index()
            reason_counts.columns = ["Approval_Reason", "Count"]
            fig_rej = px.bar(reason_counts, x="Count", y="Approval_Reason", orientation="h", title="Top Rejection Reasons")
            st.plotly_chart(fig_rej, width="stretch")
        else:
            st.success("No rejected campaigns in the current selection!")

    # Single-Campaign Rule Simulator
    with st.expander("Try a campaign scenario", expanded=False):
        sc_a, sc_b, sc_c, sc_d, sc_e = st.columns(5)
        sim_price = sc_a.number_input("Current price ($)", 1.0, 5000.0, 100.0)
        sim_cost = sc_b.number_input("Cost per unit ($)", 0.5, 5000.0, 50.0)
        sim_disc = sc_c.number_input("Offer (%)", 0.0, 80.0, 12.0)
        sim_fc = sc_d.number_input("Expected sales next 7 days", 0.0, 5000.0, 80.0)
        sim_stock = sc_e.number_input("Available units", 0.0, 5000.0, 120.0)
        sim_df = pd.DataFrame([{
            "Store_ID": "SIM", "Product_ID": "CUSTOM",
            "Price": sim_price, "Unit_Cost_Assumed": sim_cost,
            "Suggested_Discount_Pct": sim_disc, "Predicted_7_Day_Demand": sim_fc,
            "Current_Stock": sim_stock, "Recommendation_Score": 100.0,
        }])
        sim_res = m5.approve_campaigns(
            sim_df,
            campaign_budget=budget_val,
            max_discount_pct=max_disc_val,
            minimum_margin_pct=min_margin_val,
            manager_approval_discount_pct=mgr_thresh_val,
        ).iloc[0]
        st.write(
            f"**Status**: `{sim_res['Campaign_Status']}` | "
            f"**Discounted Price**: `${sim_res['Discounted_Price']:.2f}` | "
            f"**Profit/Unit**: `${sim_res['Profit_Per_Unit']:.2f}` | "
            f"**Margin**: `{sim_res['Profit_Margin_Pct']:.2f}%` | "
            f"**Estimated Profit**: `${sim_res['Estimated_Profit']:,.2f}` | "
            f"**Reason**: {sim_res['Approval_Reason']}"
        )

    app_cols = [
        "Store_ID", "Product_ID", "Region", "Category", "Target_Customer_Segment",
        "Recommendation_Score", "Price", "Unit_Cost_Assumed", "Suggested_Discount_Pct",
        "Discounted_Price", "Profit_Per_Unit", "Profit_Margin_Pct",
        "Current_Stock", "Predicted_7_Day_Demand", "Campaign_Budget_Used",
        "Estimated_Profit", "Campaign_Status", "Approval_Reason",
    ]
    avail_app = [c for c in app_cols if c in app_filtered.columns]
    st.dataframe(app_filtered[avail_app], width="stretch", hide_index=True)
    st.download_button(
        "Download Campaign Approvals CSV",
        app_filtered[avail_app].to_csv(index=False).encode("utf-8"),
        file_name="campaign_approvals_reviewed.csv",
        mime="text/csv",
    )
