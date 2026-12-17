# Part B Stage 2 — Cancellation-Risk Classification

## Leakage Audit & Class Balance
- **Training cancellation rate:** `0.0654` (`626` cancelled out of `9568` orders).
- **Leakage check:** `refund_issued` is explicitly asserted absent from `X_train` and `X_test` because refunds occur only after cancellation.

## 5-Fold Stratified CV Comparison (`data/train.csv`)

| Model | ROC-AUC | PR-AUC | F1 (@ 0.50) |
| :--- | ---: | ---: | ---: |
| LogisticRegression | 0.7759 | 0.2454 | 0.2492 |
| RandomForest | 0.7681 | 0.2467 | 0.2910 |
| GradientBoosting | 0.7859 | 0.2651 | 0.1431 |

## Cost-Optimal Threshold Tuning (Out-of-Fold)
- **Assumed costs:** False Positive = `INR 30`, False Negative = `INR 180`
- **Optimal threshold:** **`0.14`** (OOF cost `INR 88,560` vs. default `0.50` cost `INR 104,610`)

| Threshold | Precision | Recall | F1 | OOF Cost (INR) |
| ---: | ---: | ---: | ---: | ---: |
| 0.10 | 0.208 | 0.524 | 0.298 | 91,050 |
| 0.20 | 0.301 | 0.292 | 0.297 | 92,460 |
| 0.30 | 0.385 | 0.174 | 0.240 | 98,280 |
| 0.40 | 0.458 | 0.112 | 0.180 | 102,570 |
| 0.50 | 0.580 | 0.081 | 0.143 | 104,610 |
| 0.60 | 0.520 | 0.042 | 0.077 | 108,720 |
| 0.70 | 0.500 | 0.022 | 0.043 | 110,580 |

## Held-Out Test Evaluation
- **Saved model:** `GradientBoosting` (`models\cancel_pipeline.joblib`, 0.20 MB)
- **Test ROC-AUC:** `0.8031` | **PR-AUC:** `0.3295`
- **At optimal threshold `0.14`:** Precision = `0.273`, Recall = `0.465`, F1 = `0.344`, Cost = `INR 20,940` (vs. `INR 26,040` at `0.50`)
- **Confusion Matrix (test):** TN=`2041`, FP=`194`, FN=`84`, TP=`73`

## Top 10 Drivers (Permutation Importance (validation))

| Feature | Importance |
| :--- | ---: |
| `distance_km` | 0.12696 |
| `rider_load` | 0.11879 |
| `payment_mode` | 0.09512 |
| `order_value_inr` | 0.08909 |
| `weather` | 0.04383 |
| `promo_used` | 0.02843 |
| `avg_prep_min` | 0.00901 |
| `prep_time_min` | 0.00414 |
| `price_tier` | 0.00368 |
| `cuisine` | 0.00199 |
