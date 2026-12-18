# Part C — Customer Segmentation, Anomaly Detection and Restaurant Recommendation

## 1. Customer Segmentation (K-Means, `n_init=10`, `random_state=42`)

| K | WCSS (Inertia) | Dunn Index |
| ---: | ---: | ---: |
| 2 | 3587.04 | 0.1740 |
| 3 | 900.64 | 0.3342 |
| 4 | 811.79 | 0.0108 |
| 5 | 741.75 | 0.0138 |
| 6 | 702.15 | 0.0282 |
| 7 | 667.21 | 0.0282 |

- **Chosen K:** **`3`** — combining the WCSS elbow (where marginal inertia reduction tapers off) with the Dunn index (`0.3342`, the strongest inter-to-intra-cluster separation ratio among `K >= 3`).

## 2. Segment Profiles & PCA

### Unscaled Segment Profiles (`K = 3`)

| Cluster | Business Name | Size | Monthly Orders | Avg Order Value (INR) | Promo Share | Late-Night Share | Recommended Action |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| 0 | Late-Night Convenience Regulars | 338 | 5.08 | 647.27 | 0.150 | 0.402 | Pre-position riders near cloud kitchens in high-demand zones after 10 PM to cut ETA spikes. |
| 1 | Steady Everyday Customers | 842 | 3.06 | 280.62 | 0.101 | 0.054 | Use mid-week reorder reminders for previously rated restaurants to sustain order cadence. |
| 2 | Late-Night Promo Seekers | 620 | 9.01 | 421.31 | 0.451 | 0.097 | Target midnight combo bundles with small time-boxed delivery discounts between 10 PM and 1 AM. |

### PCA Explained Variance Ratio (4 Standardised Behavioural Features)

| Component | Explained Variance Ratio | Cumulative Variance |
| :--- | ---: | ---: |
| PC1 | 0.534105 | 0.534105 |
| PC2 | 0.404573 | 0.938679 |
| PC3 | 0.033699 | 0.972378 |
| PC4 | 0.027622 | 1.000000 |

- **Sum of explained-variance ratios:** `1.000000` (equals `1.0` within `1e-6`).
- **Components required for >= 95% variance:** **`3`**.

### 2D PCA Coordinates of Cluster Centroids

| Cluster | PC1 | PC2 |
| ---: | ---: | ---: |
| 0 | 1.4340 | 2.2305 |
| 1 | -1.5106 | 0.0398 |
| 2 | 1.2697 | -1.2700 |

**Limitation of PCA for these data:** PCA captures only linear combinations of standardised features, so non-linear behavioural boundaries (such as high-promo late-night bursts) are distorted in a two-dimensional projection. In addition, the principal components are mathematical mixtures of all four metrics rather than directly interpretable business axes, making stakeholder communication less intuitive than the unscaled segment means.

## 3. Anomaly Detection — Three Methods (vs. `anomaly_truth.csv`)

| Method | Flagged | True Positives | Precision | Recall | F1 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Z-score (|z| > 3 on order_value_inr) | 120 | 120 | 1.0000 | 1.0000 | 1.0000 |
| IQR rule (order_value_inr) | 156 | 120 | 0.7692 | 1.0000 | 0.8696 |
| Isolation Forest (contamination=0.01) | 120 | 117 | 0.9750 | 0.9750 | 0.9750 |

## 4. Isolation Forest Contamination Sensitivity & Deployment Decision

| Contamination | Flagged | True Positives | Precision | Recall | F1 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.005 | 60 | 60 | 1.0000 | 0.5000 | 0.6667 |
| 0.010 | 120 | 117 | 0.9750 | 0.9750 | 0.9750 |
| 0.020 | 240 | 120 | 0.5000 | 1.0000 | 0.6667 |

I would deploy **Z-score (|z| > 3 on order_value_inr)** because it achieves the highest F1 (`1.0000`) in the comparison table above. The z-score rule fails when order values are strongly skewed or when many extreme baskets inflate both the mean and standard deviation (masking). Both conditions are relevant here: `order_value_inr` is strongly right-skewed (skewness = `10.46` from Part A / combined orders), which widens the `mean ± 3·std` threshold and hides genuine anomalies.

## 5. Item-Based Collaborative Filtering

- **Matrix size:** `2996` users × `80` restaurants (`19694` ratings)
- **Matrix sparsity:** **`91.7832%`** (`91.78%` missing entries)
- **Neighbour rule:** Mean-centre each user's ratings over their training ratings; compute item-item cosine similarity on zero-filled centred columns; keep up to **10** restaurants rated by the user with positive similarity (ties broken by smaller `restaurant_id`); predict `user_mean + sum(sim * centered_rating) / sum(|sim|)` (falling back to `user_mean` if no positive neighbour, or `global_mean` if the user has no training ratings).

### Held-Out 20% Test RMSE (`seed=42`, fitted on 80% train only)

| Predictor | Test RMSE |
| :--- | ---: |
| Global-mean predictor | `1.1751` |
| Item-based collaborative filtering | **`1.0055`** |

The **item-based predictor** achieves a lower RMSE (`1.0055` vs. `1.1751`), because mean-centring removes individual user rating bias and cosine similarity exploits shared taste patterns across co-rated items—even though high matrix sparsity (`91.78%`) limits overlap for cold-start users.

### Top-5 Recommendations (Refit on All `interactions.csv` Ratings; Excludes Already-Rated)

**User 1** (`7` ratings in `interactions.csv`):

| Rank | restaurant_id | Predicted Rating |
| ---: | ---: | ---: |
| 1 | 71 | 2.469076 |
| 2 | 58 | 2.343936 |
| 3 | 56 | 2.288605 |
| 4 | 46 | 2.282392 |
| 5 | 6 | 2.278685 |

**User 2** (`6` ratings in `interactions.csv`):

| Rank | restaurant_id | Predicted Rating |
| ---: | ---: | ---: |
| 1 | 42 | 4.781524 |
| 2 | 68 | 4.723649 |
| 3 | 10 | 4.698831 |
| 4 | 8 | 4.680101 |
| 5 | 59 | 4.644614 |

**User 3** (`3` ratings in `interactions.csv`):

| Rank | restaurant_id | Predicted Rating |
| ---: | ---: | ---: |
| 1 | 1 | 4.000000 |
| 2 | 11 | 4.000000 |
| 3 | 12 | 4.000000 |
| 4 | 13 | 4.000000 |
| 5 | 14 | 4.000000 |

