# Part B Stage 1 — Delivery-Time (ETA) Regression

## Model Comparison (5-Fold CV on `data/train.csv`)

| Run | Split | MAE (min) | RMSE (min) | R² | Notes |
| :--- | :--- | ---: | ---: | ---: | :--- |
| Ridge | 5-fold CV | 3.831 | 5.091 | 0.8776 | Baseline candidate |
| RandomForest | 5-fold CV | 4.0835 | 5.4171 | 0.8614 | Baseline candidate |
| GradientBoosting | 5-fold CV | 3.717 | 4.9691 | 0.8833 | Baseline candidate |
| GradientBoosting_tuned | 5-fold CV | 3.7133 |  |  | RandomizedSearchCV best params: {'model__n_estimators': 200, 'model__max_depth': 4, 'model__learning_rate': 0.05} |
| FINAL | test (20% held-out) | 3.6376 | 5.0027 | 0.885 | Tuned GradientBoosting saved to models/eta_pipeline.joblib |

## Tuned Final Model
- **Selected model:** `GradientBoosting` (`models\eta_pipeline.joblib`, 0.48 MB)
- **Best CV params:** `{'model__n_estimators': 200, 'model__max_depth': 4, 'model__learning_rate': 0.05}`
- **Held-out test MAE:** `3.638` min | **RMSE:** `5.003` min | **R²:** `0.8850`

## Segment Error Analysis (Held-Out Test Set)

### By City
| City | Orders | MAE (min) |
| :--- | ---: | ---: |
| Bengaluru | 518 | 3.656 |
| Delhi | 450 | 3.318 |
| Hyderabad | 426 | 3.552 |
| Mumbai | 525 | 3.591 |
| Pune | 473 | 4.051 |

### By Weather
| Weather | Orders | MAE (min) |
| :--- | ---: | ---: |
| clear | 1670 | 3.594 |
| heavy_rain | 184 | 3.571 |
| missing | 46 | 4.360 |
| rain | 492 | 3.743 |
