# Model Card: Order Cancellation Risk Predictor (`cancel_v1`)

## 1. Model Details
- **Primary Artifact:** `models/cancel_pipeline.joblib`
- **Decision Threshold:** `models/cancel_threshold.json`
- **Neural Challenger:** `models/cancel_mlp.pt` (PyTorch `CancelMLP`, evaluated in `reports/partB_neural_challenger.md`)
- **Serving Endpoint:** `POST /predict/cancel-risk` (`model_version: "cancel_v1"`)
- **Task:** Binary classification predicting order cancellation risk (`prediction` in `{0, 1}` with probability `confidence`).

## 2. Intended Use & Out-of-Scope Use
- **Intended Use:** Operational risk flagging (e.g., proactive customer/restaurant outreach or kitchen delay monitoring) prior to fulfillment failure.
- **Out-of-Scope Use:** Automated account suspension, penalty assignment, or denying service to customers without human review.

## 3. Evaluation & Serving Verification
- **Offline Evaluation:** Classification metrics, threshold tuning, and feature importances are documented in `reports/partB_cancel_risk.md`; neural challenger comparison is in `reports/partB_neural_challenger.md`.
- **Serving Parity & API Checks:** Passed (`logs/api_checks.txt`: `API_CHECKS_PASSED`).
- **Observed Latency (`logs/predictions.jsonl`, 10-request sample):** `min=19.883 ms`, `p50=20.643 ms`, `p95=23.579 ms`, `max=23.579 ms`.

## 4. Responsible AI, Drift & Limitations
- **Threshold Governance:** Operating threshold is externalized in `models/cancel_threshold.json` so precision/recall tradeoffs can be audited and updated without retraining.
- **Drift Monitoring (`mlops/drift.py`):** Significant distribution shift in `distance_km` (`PSI = 0.6276`) or weather conditions requires threshold re-validation before automated interventions.
- **Limitations:** Synthetic dataset origin (`data/generate_data.py`); false positives can create unnecessary customer friction if used for hard blocks.
