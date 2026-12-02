# Zomato Order Intelligence Platform

End-to-end machine-learning, retrieval-augmented support, and MLOps system for order intelligence across data auditing, delivery-time (ETA) regression, cancellation-risk classification with a neural challenger, customer segmentation/anomaly detection/recommendation, local support triage and RAG with guardrails, and FastAPI serving.

All data in this repository is synthetic and generated deterministically with seed `2026` via `data/generate_data.py` for a fictional capstone exercise.

## Data Dictionary — `orders.csv` (Raw)

| Column | Meaning & Notes |
| :--- | :--- |
| `order_id` | Order identifier |
| `customer_id` | Joins to `customers.csv` |
| `restaurant_id` | Joins to `restaurants.csv` |
| `order_ts` | Order timestamp stored as text in two formats (`YYYY-MM-DD HH:MM` and `DD/MM/YYYY HH:MM`) |
| `city` | Order city with inconsistent casing, stray spaces, and `"Bangalore"` spelling variants |
| `items` | Number of items in the order |
| `order_value_inr` | Basket value in Indian Rupees, including some text values such as `"INR 1,240"` |
| `distance_km` | Distance in kilometres from restaurant to customer |
| `prep_time_min` | Kitchen preparation time in minutes |
| `rider_load` | Number of orders already assigned to the rider |
| `weather` | Weather condition (`clear`, `rain`, `heavy_rain`, or literal text `"NA"`) |
| `payment_mode` | Payment method (`upi`, `card`, `cod`, `wallet`) |
| `promo_used` | Promotion indicator (`0` or `1`) |
| `delivery_time_min` | Target variable for Part B Stage 1 (ETA regression, in minutes) |
| `cancelled` | Target variable for Part B Stage 2/3 (cancellation indicator, `0` or `1`) |
| `refund_issued` | Post-outcome refund flag (`0` or `1`); leaky feature for cancellation modelling |

## Other Repository Files (One Line Each)

* `README.md`: Project overview, data dictionary, architecture summary, reproduction commands, and engineering choices.
* `requirements.txt`: Pinned Python package dependencies for running data processing, models, RAG, tests, and the API.
* `Dockerfile`: Container definition building the FastAPI service on port `8000` with `0.0.0.0` binding.
* `.dockerignore`: Files and directories excluded from the Docker build context.
* `.gitignore`: Patterns excluding caches, virtual environments, `logs/predictions.jsonl`, and `chroma_store/` from Git.
* `data/generate_data.py`: Deterministic synthetic dataset generator (seed `2026`) producing all raw CSV and JSON files.
* `data/restaurants.csv`: 240 synthetic restaurants with `restaurant_id`, `cuisine`, `rating`, `avg_prep_min`, and `price_tier` (`1` to `3`).
* `data/customers.csv`: 1,800 synthetic customers with `customer_id`, `city`, `monthly_orders`, `avg_order_value_inr`, `promo_share`, and `late_night_share`.
* `data/anomaly_truth.csv`: Ground-truth `order_id` list for the 120 injected high-item, high-value anomalous orders used in Part C.
* `data/interactions.csv`: Separate rating panel (`user_id`, `restaurant_id`, `rating` from `1` to `5`) used for Part C collaborative filtering.
* `data/tickets.csv`: 600 synthetic customer support tickets (`ticket_id`, `text`, `category`) across six support categories.
* `data/help_center.json`: 18 policy documents (`doc_id`, `text`) forming the Part D retrieval and policy-answering corpus.
* `data/golden_set.json`: 16 evaluation questions paired with their `expected_doc_id` for Part D retrieval and assistant evaluation.
* `data/oos_questions.json`: 8 out-of-scope questions (near-domain and far-domain) for testing Part D threshold refusal behaviour.
* `data/train.csv`: 80% stratified training split of cleaned orders (with outlier flags and missing values preserved for pipeline imputation).
* `data/test.csv`: 20% stratified held-out test split of cleaned orders (with outlier flags and missing values preserved).
* `data/train_imputed.csv`: Training split after fitting numeric medians and `weather` mode on training data only.
* `data/test_imputed.csv`: Test split imputed using statistics learned strictly from the training split.
* `src/cleaning.py`: Reusable order cleaning, post-cleaning assertions, IQR outlier flagging, and train-only imputation functions.
* `src/features.py`: Feature engineering transformer (`build_features`) and preprocessing pipeline builders for Part B and serving.
* `scripts/partA_clean_and_audit.py`: Runs Part A cleaning, splitting, imputation, NumPy/pandas verification, EDA, and hypothesis tests.
* `scripts/partB_eta.py`: Trains, tunes, evaluates, logs, and saves the Part B Stage 1 delivery-time regression pipeline.
* `scripts/partB_cancel.py`: Trains, cross-validates, tunes cost threshold, explains via SHAP, and saves the cancellation model.
* `scripts/partB_neural.py`: Trains, validates, checkpoints, and evaluates the Part B Stage 3 PyTorch neural challenger.
* `scripts/partC_segmentation_anomaly_rec.py`: Runs Part C K-Means/PCA customer segmentation, anomaly detection, and item-based recommendations.
* `scripts/partD_build_index.py`: Builds and persists the cosine ChromaDB collection from `data/help_center.json`.
* `scripts/partD_assistant.py`: Runs Part D ticket triage, retrieval comparison, threshold sweep, guardrails, and rubric evaluation.
* `scripts/partE_serve_and_audit.py`: Runs Part E monitoring simulation, drift checks, fairness metrics, and audit checks.
* `reports/partA_data_audit.md`: Audit report covering cleaning step counts, joins, NumPy/pandas parity, EDA, and hypothesis tests.
* `reports/partB_eta_model.md`: Stage 1 report covering problem framing, feature engineering, model comparison, tuning, and segment errors.
* `reports/partB_cancel_risk.md`: Stage 2 report covering class imbalance, leakage audit, CV comparison, cost threshold, and SHAP.
* `reports/partB_neural_challenger.md`: Stage 3 report covering PyTorch architecture, training epochs, checkpoint check, and model comparison.
* `reports/partC_customer_intelligence.md`: Part C report covering customer clusters, PCA, anomaly detection results, and recommender outputs.
* `reports/partD_support_assistant.md`: Part D report covering ticket triage, retrieval metrics, threshold sweep, guardrails, and judge scores.
* `reports/partE_serving_and_responsible_ai.md`: Part E report covering API serving, release gates, monitoring, drift, fairness, privacy, and oversight.
* `experiments/experiment_log.csv`: Experiment tracking table recording Part B Stage 1 runs with `FINAL` test metrics in one row.
* `models/eta_pipeline.joblib`: Saved scikit-learn/XGBoost/ensemble delivery-time pipeline under 25 MB.
* `models/cancel_pipeline.joblib`: Saved cancellation-risk classification pipeline under 25 MB.
* `models/cancel_threshold.json`: Selected cost-optimal probability threshold and cost metrics from Stage 2 out-of-fold validation.
* `models/cancel_mlp.pt`: Saved PyTorch `state_dict` weights for the Stage 3 cancellation-risk neural challenger.
* `prompts/triage_zero_shot.txt`: Zero-shot prompt template for single-label JSON support ticket classification.
* `prompts/triage_few_shot.txt`: Few-shot prompt template with text-disjoint examples for single-label JSON ticket classification.
* `prompts/rag_answer.txt`: Grounded policy-answering prompt template requiring context-only answers and explicit refusal when unknown.
* `prompts/judge_rubric.txt`: Five-dimension (`1` to `5`) evaluation rubric prompt for scoring assistant responses.
* `app/main.py`: FastAPI application exposing health, info, ETA prediction, cancellation-risk prediction, and support endpoints.
* `guardrails/input_guard.py`: Two-level prompt-injection check and harmful-content handling logic.
* `guardrails/output_guard.py`: Response guardrails masking PII and filtering links against a domain allow-list.
* `mlops/pipeline_gates.py`: Automated data-quality, model, and output release gates exiting non-zero on failure.
* `mlops/monitoring.py`: In-memory counters, gauge, and latency percentile tracker paired with JSONL prediction logging.
* `mlops/drift.py`: Two-sample KS test and PSI drift detector across numeric features and four-category `weather`.
* `tests/api_checks.py`: Plain Python assertion suite verifying FastAPI endpoints, 422 validation, parity, and guardrails.
* `docs/verification_log.md`: Verbatim command outputs, gate runs, Docker build/health checks, and test logs.
* `docs/model_card_eta.md`: Model card documenting intended use, data, segment performance, limitations, and ethics for ETA.
* `docs/model_card_cancel_risk.md`: Model card documenting intended use, data, metrics, limitations, and ethics for cancellation risk.
* `docs/decisions.md`: Architecture and engineering decision log plus risk register for the project.
* `logs/predictions.jsonl`: Gitignored runtime log file recording structured prediction telemetry without raw payloads or PII.
* `chroma_store/`: Gitignored local ChromaDB persistence directory rebuilt by `scripts/partD_build_index.py`.

## Reproduction Commands (To Be Updated as Stages Are Completed)

Run commands from the repository root with `PYTHONPATH=.` once each stage script is implemented.