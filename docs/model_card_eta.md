# Model Card: Delivery ETA Predictor (`eta_v1`)

## 1. Model Details
- **Artifact:** `models/eta_pipeline.joblib`
- **Serving Endpoint:** `POST /predict/eta` (`model_version: "eta_v1"`)
- **Task:** Regression predicting order delivery time (ETA in minutes) from order, restaurant, distance, and weather/contextual features.
- **Training & Evaluation Data:** `data/train.csv`, `data/train_imputed.csv`, `data/test.csv` (2,392 rows, 17 columns), `data/test_imputed.csv`.

## 2. Intended Use & Out-of-Scope Use
- **Intended Use:** Real-time ETA estimation for food delivery orders in the Zomato Order Intelligence serving pipeline.
- **Out-of-Scope Use:** Dynamic pricing, driver disciplinary scoring, or deployment to cities/weather regimes outside the synthetic training distribution without recalibration.

## 3. Evaluation & Serving Verification
- **Offline Evaluation:** Full baseline and feature-engineered regression metrics are documented in `reports/partB_eta_model.md`.
- **Serving Parity & API Checks:** Passed (`logs/api_checks.txt`: `API_CHECKS_PASSED`).
- **Observed Latency (`logs/predictions.jsonl`, 10-request sample):** `min=19.883 ms`, `p50=20.643 ms`, `p95=23.579 ms`, `max=23.579 ms`.

## 4. Drift Monitoring & Limitations
- **Drift Sensitivity (`mlops/drift.py`):** Unshifted `data/test.csv` yields `distance_km` PSI `0.0` (`no drift`); shifted test data (`build_shifted_test(test_df, seed=42)`, `distance_km + 4`, `heavy_rain` at 25%) triggers `distance_km` PSI `0.6276` (`significant drift`).
- **Limitations:** Trained on synthetic data (`data/generate_data.py`); performance degrades under sudden traffic, distance, or extreme weather shifts unless monitored and retrained.
