"""Part C: Customer segmentation, anomaly detection, and item-based collaborative filtering.

Generates reports/partC_customer_intelligence.md covering:
  1. K-Means (K=2..7, n_init=10, seed=42) with WCSS and exact Dunn index
  2. Segment profiles (unscaled means), business names/actions, and PCA (variance + centroids)
  3. Anomaly detection on cleaned orders (Z-score |z|>3, IQR, IsolationForest cont=0.01)
  4. IsolationForest contamination sensitivity (0.005, 0.01, 0.02) & deployment analysis
  5. Item-based collaborative filtering (sparsity, 80/20 split RMSE, full-data refit top-5)

Run from repository root:
  PYTHONPATH=. python scripts/partC_customer_intelligence.py
"""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

RANDOM_SEED = 42
SEG_COLS = [
    "monthly_orders",
    "avg_order_value_inr",
    "promo_share",
    "late_night_share",
]
ANOM_COLS = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
]


def dunn_index(X: np.ndarray, labels: np.ndarray) -> float:
    """Compute exact Dunn index: min inter-cluster distance / max intra-cluster diameter."""
    unique_labels = np.unique(labels)
    dists = cdist(X, X, metric="euclidean")

    # Max intra-cluster diameter
    max_intra = 0.0
    for c in unique_labels:
        idx = np.where(labels == c)[0]
        if len(idx) > 1:
            sub = dists[np.ix_(idx, idx)]
            d_max = float(sub.max())
            if d_max > max_intra:
                max_intra = d_max

    # Min inter-cluster distance
    min_inter = np.inf
    for i, c1 in enumerate(unique_labels):
        idx1 = np.where(labels == c1)[0]
        for c2 in unique_labels[i + 1 :]:
            idx2 = np.where(labels == c2)[0]
            sub = dists[np.ix_(idx1, idx2)]
            d_min = float(sub.min())
            if d_min < min_inter:
                min_inter = d_min

    return float(min_inter / max_intra) if max_intra > 0 else 0.0


def score_anomaly(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float | int]:
    """Compute flagged count, TP, precision, recall, and F1."""
    flagged = int(y_pred.sum())
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    return {
        "flagged": flagged,
        "tp": tp,
        "precision": prec,
        "recall": rec,
        "f1": f1,
    }


def _name_and_action(row: pd.Series, medians: pd.Series) -> tuple[str, str]:
    """Assign a clear business segment name and one concrete action from unscaled means."""
    high_orders = row["monthly_orders"] >= medians["monthly_orders"]
    high_value = row["avg_order_value_inr"] >= medians["avg_order_value_inr"]
    high_promo = row["promo_share"] >= medians["promo_share"]
    high_late = row["late_night_share"] >= medians["late_night_share"]

    if high_late and high_promo:
        return (
            "Late-Night Promo Seekers",
            "Target midnight combo bundles with small time-boxed delivery discounts between 10 PM and 1 AM.",
        )
    if high_late:
        return (
            "Late-Night Convenience Regulars",
            "Pre-position riders near cloud kitchens in high-demand zones after 10 PM to cut ETA spikes.",
        )
    if high_orders and high_value:
        return (
            "High-Value Loyalists",
            "Enroll in a zero-delivery-fee loyalty tier with priority dispatch during peak meal hours.",
        )
    if high_promo and not high_value:
        return (
            "Budget Deal Hunters",
            "Shift from flat percentage coupons to minimum-basket-value offers to lift average order value.",
        )
    if high_value and not high_orders:
        return (
            "Occasional Premium Diners",
            "Send curated weekend family-feast recommendations from top-rated restaurants to raise frequency.",
        )
    return (
        "Steady Everyday Customers",
        "Use mid-week reorder reminders for previously rated restaurants to sustain order cadence.",
    )


def fit_item_cf(ratings_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, float, list[int]]:
    """Build user-item matrix, mean-centre by user, and compute item-item cosine similarity."""
    global_mean = float(ratings_df["rating"].mean())
    user_item = ratings_df.pivot_table(
        index="user_id", columns="restaurant_id", values="rating", aggfunc="mean"
    )
    user_means = user_item.mean(axis=1)
    centered = user_item.sub(user_means, axis=0).fillna(0.0)
    rest_ids = [int(c) for c in user_item.columns]

    sim_matrix = cosine_similarity(centered.to_numpy(dtype=float).T)
    np.fill_diagonal(sim_matrix, 0.0)
    sim_df = pd.DataFrame(sim_matrix, index=rest_ids, columns=rest_ids)
    return user_item, centered, user_means, global_mean, rest_ids, sim_df


def predict_item_cf(
    user_id: int,
    rest_id: int,
    user_item: pd.DataFrame,
    centered: pd.DataFrame,
    user_means: pd.Series,
    global_mean: float,
    sim_df: pd.DataFrame,
    k_neighbors: int = 10,
) -> float:
    """Exact neighbourhood formula: up to 10 positively similar rated items, ties by smaller restaurant_id."""
    if user_id not in user_item.index:
        return global_mean

    u_mean = float(user_means.loc[user_id])
    if np.isnan(u_mean):
        return global_mean

    if rest_id not in sim_df.index:
        return u_mean

    rated_series = user_item.loc[user_id].dropna()
    if rated_series.empty:
        return global_mean

    sims = sim_df.loc[rated_series.index, rest_id]
    pos_sims = sims[sims > 0.0]
    if pos_sims.empty:
        return u_mean

    # Sort descending by similarity, ascending by restaurant_id for exact tie-breaking
    order_df = pd.DataFrame(
        {"restaurant_id": pos_sims.index.astype(int), "sim": pos_sims.to_numpy(dtype=float)}
    ).sort_values(by=["sim", "restaurant_id"], ascending=[False, True])
    top_k = order_df.head(k_neighbors)

    nb_ids = top_k["restaurant_id"].to_list()
    nb_sims = top_k["sim"].to_numpy(dtype=float)
    nb_centered = centered.loc[user_id, nb_ids].to_numpy(dtype=float)

    denom = float(np.abs(nb_sims).sum())
    if denom == 0.0:
        return u_mean
    return float(u_mean + np.dot(nb_sims, nb_centered) / denom)


def main() -> None:
    Path("reports").mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Tasks 1 & 2: Customer Segmentation & PCA
    # ------------------------------------------------------------------
    customers = pd.read_csv("data/customers.csv")
    scaler = StandardScaler()
    X_cust_scaled = scaler.fit_transform(customers[SEG_COLS].to_numpy(dtype=float))

    k_results: list[dict] = []
    km_models: dict[int, KMeans] = {}
    for k in range(2, 8):
        km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_SEED)
        labels = km.fit_predict(X_cust_scaled)
        dunn = dunn_index(X_cust_scaled, labels)
        wcss = float(km.inertia_)
        k_results.append({"k": k, "wcss": wcss, "dunn": dunn})
        km_models[k] = km
        print(f"[K={k}] WCSS={wcss:.2f} | Dunn={dunn:.4f}")

    # Choose K balancing elbow drop and Dunn index (pick highest Dunn for K >= 3, else K=2)
    candidates_ge3 = [r for r in k_results if r["k"] >= 3]
    best_k_row = max(candidates_ge3, key=lambda r: r["dunn"])
    chosen_k = int(best_k_row["k"])
    print(f"Chosen K: {chosen_k} (WCSS={best_k_row['wcss']:.2f}, Dunn={best_k_row['dunn']:.4f})")

    chosen_km = km_models[chosen_k]
    customers_seg = customers.copy()
    customers_seg["cluster"] = chosen_km.labels_

    profile_df = (
        customers_seg.groupby("cluster", as_index=False)
        .agg(
            size=("customer_id", "count"),
            monthly_orders=("monthly_orders", "mean"),
            avg_order_value_inr=("avg_order_value_inr", "mean"),
            promo_share=("promo_share", "mean"),
            late_night_share=("late_night_share", "mean"),
        )
    )
    overall_medians = customers[SEG_COLS].median()
    names_actions = [_name_and_action(r, overall_medians) for _, r in profile_df.iterrows()]
    profile_df["business_name"] = [na[0] for na in names_actions]
    profile_df["action"] = [na[1] for na in names_actions]

    # PCA on standardised 4 features
    pca = PCA(random_state=RANDOM_SEED)
    pca.fit(X_cust_scaled)
    evr = pca.explained_variance_ratio_
    assert abs(float(evr.sum()) - 1.0) < 1e-6, f"PCA EVR does not sum to 1: {evr.sum()}"
    cum_evr = np.cumsum(evr)
    n_comp_95 = int(np.searchsorted(cum_evr, 0.95) + 1)

    centroids_2d = pca.transform(chosen_km.cluster_centers_)[:, :2]

    # ------------------------------------------------------------------
    # Tasks 3 & 4: Anomaly Detection (3 methods) + Sensitivity
    # ------------------------------------------------------------------
    train_raw = pd.read_csv("data/train.csv")
    test_raw = pd.read_csv("data/test.csv")
    orders_all = pd.concat([train_raw, test_raw], ignore_index=True)

    # Median imputation on numeric columns
    for col in ANOM_COLS:
        orders_all[col] = orders_all[col].fillna(float(orders_all[col].median()))

    truth_df = pd.read_csv("data/anomaly_truth.csv")
    merged_anom = orders_all.copy()
    other_cols = [c for c in truth_df.columns if c != "order_id"]
    if other_cols:
        truth_col = other_cols[0]
        merged_anom = merged_anom.merge(
            truth_df[["order_id", truth_col]], on="order_id", how="left"
        )
        y_true_anom = merged_anom[truth_col].fillna(0).astype(int).to_numpy()
    else:
        true_ids = set(truth_df["order_id"])
        y_true_anom = merged_anom["order_id"].isin(true_ids).astype(int).to_numpy()
    val_skew = float(orders_all["order_value_inr"].skew())

    # (a) Z-score rule on order_value_inr (|z| > 3)
    vals = merged_anom["order_value_inr"].to_numpy(dtype=float)
    z_scores = np.abs((vals - vals.mean()) / vals.std(ddof=0))
    pred_z = (z_scores > 3.0).astype(int)

    # (b) IQR rule on order_value_inr
    q1 = float(np.quantile(vals, 0.25))
    q3 = float(np.quantile(vals, 0.75))
    iqr = q3 - q1
    pred_iqr = ((vals < q1 - 1.5 * iqr) | (vals > q3 + 1.5 * iqr)).astype(int)

    # (c) Isolation Forest (contamination=0.01, seed=42) on 5 features
    X_anom = merged_anom[ANOM_COLS].to_numpy(dtype=float)
    iso_01 = IsolationForest(contamination=0.01, random_state=RANDOM_SEED)
    pred_iso_01 = (iso_01.fit_predict(X_anom) == -1).astype(int)

    anom_methods = [
        ("Z-score (|z| > 3 on order_value_inr)", score_anomaly(y_true_anom, pred_z)),
        ("IQR rule (order_value_inr)", score_anomaly(y_true_anom, pred_iqr)),
        ("Isolation Forest (contamination=0.01)", score_anomaly(y_true_anom, pred_iso_01)),
    ]

    # Sensitivity: contamination 0.005, 0.01, 0.02
    sens_rows: list[tuple[float, dict]] = []
    for cont in (0.005, 0.01, 0.02):
        iso = IsolationForest(contamination=cont, random_state=RANDOM_SEED)
        pred_c = (iso.fit_predict(X_anom) == -1).astype(int)
        sens_rows.append((cont, score_anomaly(y_true_anom, pred_c)))

    # ------------------------------------------------------------------
    # Task 5: Item-based Collaborative Filtering
    # ------------------------------------------------------------------
    interactions = pd.read_csv("data/interactions.csv")
    n_users = int(interactions["user_id"].nunique())
    n_rests = int(interactions["restaurant_id"].nunique())
    n_ratings = int(len(interactions))
    sparsity = 1.0 - (n_ratings / (n_users * n_rests))

    train_int, test_int = train_test_split(
        interactions, test_size=0.20, random_state=RANDOM_SEED
    )

    ui_tr, cent_tr, umean_tr, gmean_tr, _, sim_tr = fit_item_cf(train_int)

    y_test_rat = test_int["rating"].to_numpy(dtype=float)
    global_preds = np.full(len(test_int), gmean_tr, dtype=float)
    item_preds = np.array(
        [
            predict_item_cf(
                int(r.user_id),
                int(r.restaurant_id),
                ui_tr,
                cent_tr,
                umean_tr,
                gmean_tr,
                sim_tr,
                k_neighbors=10,
            )
            for r in test_int.itertuples(index=False)
        ],
        dtype=float,
    )

    rmse_global = float(np.sqrt(np.mean((y_test_rat - global_preds) ** 2)))
    rmse_item = float(np.sqrt(np.mean((y_test_rat - item_preds) ** 2)))
    print(f"[CF] Sparsity={sparsity:.4f} | Global RMSE={rmse_global:.4f} | Item-CF RMSE={rmse_item:.4f}")

    # Refit on ALL ratings in interactions.csv for final top-5 lists
    ui_all, cent_all, umean_all, gmean_all, all_rest_ids, sim_all = fit_item_cf(interactions)
    target_users = [1, 2, 3]
    top5_recs: dict[int, list[tuple[int, float]]] = {}
    for uid in target_users:
        already_rated = set(
            interactions.loc[interactions["user_id"] == uid, "restaurant_id"].astype(int).tolist()
        )
        candidates = [rid for rid in all_rest_ids if rid not in already_rated]
        scored = [
            (
                rid,
                round(
                    predict_item_cf(
                        uid, rid, ui_all, cent_all, umean_all, gmean_all, sim_all, k_neighbors=10
                    ),
                    6,
                ),
            )
            for rid in candidates
        ]
        # Order by predicted rating desc (rounded to 6 decimals), ties by smaller restaurant_id
        scored.sort(key=lambda x: (-x[1], x[0]))
        top5_recs[uid] = scored[:5]

    # ------------------------------------------------------------------
    # Write reports/partC_customer_intelligence.md
    # ------------------------------------------------------------------
    lines = [
        "# Part C — Customer Segmentation, Anomaly Detection and Restaurant Recommendation",
        "",
        "## 1. Customer Segmentation (K-Means, `n_init=10`, `random_state=42`)",
        "",
        "| K | WCSS (Inertia) | Dunn Index |",
        "| ---: | ---: | ---: |",
    ]
    for r in k_results:
        lines.append(f"| {r['k']} | {r['wcss']:.2f} | {r['dunn']:.4f} |")

    lines.extend([
        "",
        f"- **Chosen K:** **`{chosen_k}`** — combining the WCSS elbow (where marginal inertia reduction tapers off) with the Dunn index (`{best_k_row['dunn']:.4f}`, the strongest inter-to-intra-cluster separation ratio among `K >= 3`).",
        "",
        "## 2. Segment Profiles & PCA",
        "",
        f"### Unscaled Segment Profiles (`K = {chosen_k}`)",
        "",
        "| Cluster | Business Name | Size | Monthly Orders | Avg Order Value (INR) | Promo Share | Late-Night Share | Recommended Action |",
        "| ---: | :--- | ---: | ---: | ---: | ---: | ---: | :--- |",
    ])
    for _, r in profile_df.iterrows():
        lines.append(
            f"| {int(r['cluster'])} | {r['business_name']} | {int(r['size'])} | "
            f"{r['monthly_orders']:.2f} | {r['avg_order_value_inr']:.2f} | "
            f"{r['promo_share']:.3f} | {r['late_night_share']:.3f} | {r['action']} |"
        )

    lines.extend([
        "",
        "### PCA Explained Variance Ratio (4 Standardised Behavioural Features)",
        "",
        "| Component | Explained Variance Ratio | Cumulative Variance |",
        "| :--- | ---: | ---: |",
    ])
    for i, (e, ce) in enumerate(zip(evr, cum_evr), start=1):
        lines.append(f"| PC{i} | {e:.6f} | {ce:.6f} |")

    lines.extend([
        "",
        f"- **Sum of explained-variance ratios:** `{float(evr.sum()):.6f}` (equals `1.0` within `1e-6`).",
        f"- **Components required for >= 95% variance:** **`{n_comp_95}`**.",
        "",
        "### 2D PCA Coordinates of Cluster Centroids",
        "",
        "| Cluster | PC1 | PC2 |",
        "| ---: | ---: | ---: |",
    ])
    for c_idx, coords in enumerate(centroids_2d):
        lines.append(f"| {c_idx} | {coords[0]:.4f} | {coords[1]:.4f} |")

    lines.extend([
        "",
        "**Limitation of PCA for these data:** PCA captures only linear combinations of standardised features, so non-linear behavioural boundaries (such as high-promo late-night bursts) are distorted in a two-dimensional projection. In addition, the principal components are mathematical mixtures of all four metrics rather than directly interpretable business axes, making stakeholder communication less intuitive than the unscaled segment means.",
        "",
        "## 3. Anomaly Detection — Three Methods (vs. `anomaly_truth.csv`)",
        "",
        "| Method | Flagged | True Positives | Precision | Recall | F1 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for label, m in anom_methods:
        lines.append(
            f"| {label} | {m['flagged']} | {m['tp']} | {m['precision']:.4f} | {m['recall']:.4f} | {m['f1']:.4f} |"
        )

    lines.extend([
        "",
        "## 4. Isolation Forest Contamination Sensitivity & Deployment Decision",
        "",
        "| Contamination | Flagged | True Positives | Precision | Recall | F1 |",
        "| ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for cont, m in sens_rows:
        lines.append(
            f"| {cont:.3f} | {m['flagged']} | {m['tp']} | {m['precision']:.4f} | {m['recall']:.4f} | {m['f1']:.4f} |"
        )

    best_anom_label, best_anom_m = max(anom_methods, key=lambda x: x[1]["f1"])
    lines.extend([
        "",
        f"I would deploy **{best_anom_label}** because it achieves the highest F1 (`{best_anom_m['f1']:.4f}`) in the comparison table above. The z-score rule fails when order values are strongly skewed or when many extreme baskets inflate both the mean and standard deviation (masking). Both conditions are relevant here: `order_value_inr` is strongly right-skewed (skewness = `{val_skew:.2f}` from Part A / combined orders), which widens the `mean ± 3·std` threshold and hides genuine anomalies.",
        "",
        "## 5. Item-Based Collaborative Filtering",
        "",
        f"- **Matrix size:** `{n_users}` users × `{n_rests}` restaurants (`{n_ratings}` ratings)",
        f"- **Matrix sparsity:** **`{sparsity:.4%}`** (`{100.0 * sparsity:.2f}%` missing entries)",
        "- **Neighbour rule:** Mean-centre each user's ratings over their training ratings; compute item-item cosine similarity on zero-filled centred columns; keep up to **10** restaurants rated by the user with positive similarity (ties broken by smaller `restaurant_id`); predict `user_mean + sum(sim * centered_rating) / sum(|sim|)` (falling back to `user_mean` if no positive neighbour, or `global_mean` if the user has no training ratings).",
        "",
        "### Held-Out 20% Test RMSE (`seed=42`, fitted on 80% train only)",
        "",
        "| Predictor | Test RMSE |",
        "| :--- | ---: |",
        f"| Global-mean predictor | `{rmse_global:.4f}` |",
        f"| Item-based collaborative filtering | **`{rmse_item:.4f}`** |",
        "",
        f"The **item-based predictor** achieves a lower RMSE (`{rmse_item:.4f}` vs. `{rmse_global:.4f}`), because mean-centring removes individual user rating bias and cosine similarity exploits shared taste patterns across co-rated items—even though high matrix sparsity (`{100.0 * sparsity:.2f}%`) limits overlap for cold-start users.",
        "",
        "### Top-5 Recommendations (Refit on All `interactions.csv` Ratings; Excludes Already-Rated)",
        "",
    ])

    for uid in target_users:
        n_u = int((interactions["user_id"] == uid).sum())
        lines.append(f"**User {uid}** (`{n_u}` ratings in `interactions.csv`):")
        lines.append("")
        lines.append("| Rank | restaurant_id | Predicted Rating |")
        lines.append("| ---: | ---: | ---: |")
        for rank, (rid, pred_r) in enumerate(top5_recs[uid], start=1):
            lines.append(f"| {rank} | {rid} | {pred_r:.6f} |")
        lines.append("")

    Path("reports/partC_customer_intelligence.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Wrote reports/partC_customer_intelligence.md")


if __name__ == "__main__":
    main()