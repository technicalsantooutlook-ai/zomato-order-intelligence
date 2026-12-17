# Part B Stage 3 — PyTorch Neural Challenger (`CancelMLP`)

## Architecture & Training Setup
- **Model:** `CancelMLP` (`36 -> 64 -> 32 -> 1`, BatchNorm1d, ReLU, Dropout `0.25/0.15`)
- **Loss & Optimizer:** `BCEWithLogitsLoss(pos_weight=14.28)`, `AdamW(lr=0.001, weight_decay=0.0001)`
- **Data Split & Leakage Control:** Internal 80/20 stratified train/validation split from `data/train.csv`; `data/test.csv` held out until final evaluation; `refund_issued` excluded.
- **Best Checkpoint:** `models\cancel_mlp.pt` at epoch `6` (validation PR-AUC `0.3085`)

## Selected Training Epochs

| Epoch | Train Loss | Val ROC-AUC | Val PR-AUC |
| ---: | ---: | ---: | ---: |
| 1 | 1.2862 | 0.7529 | 0.2085 |
| 5 | 1.0275 | 0.8034 | 0.2990 |
| 6 | 1.0098 | 0.7987 | 0.3085 |
| 10 | 0.9567 | 0.7925 | 0.2880 |
| 15 | 0.9280 | 0.7872 | 0.2920 |
| 20 | 0.8861 | 0.7831 | 0.2918 |
| 25 | 0.8733 | 0.7866 | 0.2872 |
| 30 | 0.8441 | 0.7801 | 0.2782 |

## Held-Out Test Comparison vs. Stage 2

| Model | Threshold | Test ROC-AUC | Test PR-AUC | Test Cost (INR) |
| :--- | ---: | ---: | ---: | ---: |
| Stage 2 GradientBoosting | `0.14` | `0.8031` | `0.3295` | `INR 20,940` |
| Stage 3 CancelMLP (PyTorch) | `0.72` | `0.7990` | `0.3341` | `INR 20,280` |

- **MLP Test Precision:** `0.298` | **Recall:** `0.465` | **F1:** `0.363`
- **MLP Test Confusion Matrix:** TN=`2063`, FP=`172`, FN=`84`, TP=`73`
- **Validation Cost at Optimal Threshold (`0.72`):** `INR 15,930`
