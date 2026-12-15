"""Module 1 - Customer Intelligence (K-Means clustering on RFM features).

Input : customer transactions (customer_id, purchase_date, amount)
Output: one row per customer with RFM values, cluster number and business segment,
        plus a segment summary used by Module 4.
"""
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler

import config


# --------------------------------------------------------------- data
def generate_synthetic_transactions(snapshot_date, n_customers=config.N_CUSTOMERS,
                                    seed=config.RANDOM_STATE):
    """Create a synthetic purchase history (the dataset has no customer rows).

    Also returns the true archetype per customer so the clustering can be sanity-checked.
    """
    rng = np.random.default_rng(seed)
    snapshot = pd.Timestamp(snapshot_date)
    names = list(config.SEGMENT_PROFILES)
    shares = np.array([config.SEGMENT_PROFILES[n]["share"] for n in names])
    archetypes = rng.choice(names, size=n_customers, p=shares / shares.sum())

    rows, truth = [], {}
    for i, arch in enumerate(archetypes):
        p = config.SEGMENT_PROFILES[arch]
        cid = f"C{i + 1:05d}"
        truth[cid] = arch
        recency = rng.integers(*p["recency"], endpoint=True)
        span = rng.integers(*p["span"], endpoint=True)
        n = int(rng.integers(*p["n"], endpoint=True))
        last = snapshot - pd.Timedelta(days=int(recency))
        first = last - pd.Timedelta(days=int(span))
        offsets = rng.uniform(0, span, size=max(n - 2, 0))
        dates = [first, last][: min(n, 2)] + [first + pd.Timedelta(days=float(o)) for o in offsets]
        basket = rng.uniform(*p["basket"])
        amounts = rng.lognormal(mean=np.log(basket), sigma=0.35, size=len(dates))
        for d, a in zip(dates, amounts):
            rows.append((cid, d.normalize(), round(float(a), 2)))
    tx = pd.DataFrame(rows, columns=["customer_id", "purchase_date", "amount"])
    return tx, pd.Series(truth, name="true_segment")


# --------------------------------------------------------------- features
def build_rfm(transactions, snapshot_date):
    """Recency, Frequency, Monetary (+ tenure, used only to name clusters)."""
    snapshot = pd.Timestamp(snapshot_date)
    g = transactions.groupby("customer_id")
    rfm = pd.DataFrame({
        "recency_days": (snapshot - g["purchase_date"].max()).dt.days,
        "frequency": g.size(),
        "monetary": g["amount"].sum().round(2),
        "tenure_days": (snapshot - g["purchase_date"].min()).dt.days,
    })
    return rfm


def _model_matrix(rfm):
    """Log-transform skewed counts/amounts, then standardise."""
    x = pd.DataFrame({
        "recency": rfm["recency_days"],
        "frequency": np.log1p(rfm["frequency"]),
        "monetary": np.log1p(rfm["monetary"]),
    })
    return StandardScaler().fit_transform(x)


def silhouette_report(rfm, k_range=config.K_RANGE_FOR_REPORT):
    X = _model_matrix(rfm)
    out = {}
    for k in k_range:
        if k >= len(X):
            continue
        labels = KMeans(n_clusters=k, n_init=10, random_state=config.RANDOM_STATE).fit_predict(X)
        out[k] = round(float(silhouette_score(X, labels, sample_size=min(2000, len(X)),
                                             random_state=config.RANDOM_STATE)), 3)
    return out


def evaluate_clustering(rfm_with_clusters, truth=None, k_range=config.K_RANGE_FOR_REPORT):
    """Compute clustering quality metrics and optional agreement with synthetic truth."""
    X = _model_matrix(rfm_with_clusters)
    labels = rfm_with_clusters["cluster"].to_numpy()
    n_clusters = int(rfm_with_clusters["cluster"].nunique())
    sil_by_k = silhouette_report(rfm_with_clusters, k_range=k_range)
    selected_sil = (
        sil_by_k[n_clusters]
        if n_clusters in sil_by_k
        else round(float(silhouette_score(X, labels, sample_size=min(2000, len(X)),
                                          random_state=config.RANDOM_STATE)), 3)
    )
    km = KMeans(n_clusters=n_clusters, n_init=10, random_state=config.RANDOM_STATE).fit(X)
    metrics_dict = {
        "algorithm": "KMeans (RFM)",
        "selected_k": n_clusters,
        "customer_count": int(len(rfm_with_clusters)),
        "silhouette_score": selected_sil,
        "davies_bouldin_score": round(float(davies_bouldin_score(X, labels)), 3),
        "calinski_harabasz_score": round(float(calinski_harabasz_score(X, labels)), 2),
        "inertia": round(float(km.inertia_), 2),
        "silhouette_by_k": {str(k): v for k, v in sil_by_k.items()},
    }
    if truth is not None and "segment" in rfm_with_clusters.columns:
        indexed = rfm_with_clusters.set_index("customer_id") if "customer_id" in rfm_with_clusters.columns else rfm_with_clusters
        aligned_truth = truth.reindex(indexed.index)
        valid = aligned_truth.notna()
        if valid.any():
            agreement = float((indexed.loc[valid, "segment"] == aligned_truth[valid]).mean())
            metrics_dict["archetype_agreement_pct"] = round(agreement * 100, 2)
    return metrics_dict


# --------------------------------------------------------------- naming clusters
def _name_clusters(rfm, labels, k):
    """Give each cluster number a business name by matching it to the closest prototype."""
    if k != len(config.SEGMENT_PROTOTYPES):
        return {c: f"Cluster {c + 1}" for c in range(k)}
    feats = pd.DataFrame({
        "r": rfm["recency_days"], "f": np.log1p(rfm["frequency"]),
        "m": np.log1p(rfm["monetary"]), "t": rfm["tenure_days"],
    })
    cent = feats.groupby(labels).mean()
    z = (cent - feats.mean()) / feats.std(ddof=0)          # standardised centroids
    names = list(config.SEGMENT_PROTOTYPES)
    protos = np.array([config.SEGMENT_PROTOTYPES[n] for n in names])
    cost = ((z.values[:, None, :] - protos[None, :, :]) ** 2).sum(axis=2)
    rows, cols = linear_sum_assignment(cost)               # one name per cluster
    return {int(z.index[r]): names[c] for r, c in zip(rows, cols)}


# --------------------------------------------------------------- main entry point
def run(transactions, snapshot_date, n_clusters=config.N_CLUSTERS):
    rfm = build_rfm(transactions, snapshot_date)
    X = _model_matrix(rfm)
    km = KMeans(n_clusters=n_clusters, n_init=10, random_state=config.RANDOM_STATE)
    rfm["cluster"] = km.fit_predict(X)
    mapping = _name_clusters(rfm, rfm["cluster"].values, n_clusters)
    rfm["segment"] = rfm["cluster"].map(mapping)

    summary = (rfm.groupby("segment")
               .agg(customers=("segment", "size"),
                    avg_recency_days=("recency_days", "mean"),
                    avg_frequency=("frequency", "mean"),
                    avg_monetary=("monetary", "mean"),
                    total_revenue=("monetary", "sum"))
               .round(2))
    summary["customer_share"] = (summary["customers"] / summary["customers"].sum()).round(3)
    summary["revenue_share"] = (summary["total_revenue"] / summary["total_revenue"].sum()).round(3)
    # 0-1 index of how valuable the segment is to the business (used by Module 4)
    summary["value_index"] = (summary["revenue_share"] / summary["revenue_share"].max()).round(3)
    return rfm.reset_index(), summary.reset_index()


if __name__ == "__main__":
    snap = "2024-01-02"
    tx, truth = generate_synthetic_transactions(snap)
    print("Silhouette by k:", silhouette_report(build_rfm(tx, snap)))
    customers, seg = run(tx, snap)
    print(seg.to_string(index=False))
    match = (customers.set_index("customer_id")["segment"] == truth).mean()
    print(f"Agreement with synthetic archetypes: {match:.1%}")
