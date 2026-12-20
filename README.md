# Zomato Order Intelligence Platform

An end-to-end machine learning, retrieval-augmented support, and MLOps system for food-delivery order intelligence. The platform spans data auditing and cleaning, delivery-time (ETA) regression, cancellation-risk classification with a PyTorch neural challenger, customer intelligence (segmentation, anomaly detection, and recommendations), guarded local RAG support, and containerized FastAPI serving with drift monitoring.

> **Synthetic Data Notice:** All datasets in this repository are synthetically generated deterministically (seed `2026`) via `data/generate_data.py` for capstone evaluation.

---

## System Architecture & Capstone Scope

| Stage | Focus Area | Key Artifacts |
| :--- | :--- | :--- |
| **Part A** | Data Audit, Cleaning & Splits | `src/cleaning.py`, `scripts/partA_clean_and_audit.py`, `reports/partA_data_audit.md` |
| **Part B** | ETA Regression, Cancellation Risk & PyTorch MLP Challenger | `src/features.py`, `scripts/partB_*.py`, `models/*.joblib`, `models/cancel_mlp.pt`, `reports/partB_*.md` |
| **Part C** | Customer Segmentation, Anomaly Detection & Recommendations | `scripts/partC_customer_intelligence.py`, `data/anomaly_truth.csv`, `data/interactions.csv`, `reports/partC_customer_intelligence.md` |
| **Part D** | Ticket Triage, Local ChromaDB RAG & Guardrails | `scripts/partD_build_index.py`, `scripts/partD_run_eval.py`, `prompts/*.txt`, `guardrails/*.py`, `reports/partD_support_assistant.md` |
| **Part E** | FastAPI Serving, Release Gates, Drift & Responsible AI | `app/main.py`, `mlops/*.py`, `tests/api_checks.py`, `docs/*.md`, `reports/partE_serving_and_responsible_ai.md` |

---

## Key Verification Highlights (Part E)

* **API & Serving Parity:** `tests/api_checks.py` verified all endpoints (`/predict/eta`, `/predict/cancel-risk`, health, info, and support guardrails) — recorded as `API_CHECKS_PASSED` in `logs/api_checks.txt`.
* **Observed Latency (`logs/predictions.jsonl`):** `min = 19.883 ms`, `P50 = 20.643 ms`, `P95 = 23.579 ms`, `max = 23.579 ms` across captured serving logs.
* **Drift Detection (`mlops/drift.py`):** Validated on `data/test.csv` (`2,392` rows, `17` columns). Unshifted `distance_km` yields `PSI = 0.0` (`no drift`), while the seeded shift (`build_shifted_test(test_df, seed=42)`) triggers `PSI = 0.6276` (`significant drift`).
* **Governance & Auditability:** Full verification logs, model cards, and architecture decisions are documented in `docs/verification_log.md`, `docs/model_card_eta.md`, `docs/model_card_cancel_risk.md`, and `docs/decisions.md`.

---

## Data Dictionary — `orders.csv` (Raw)

| Column | Meaning & Notes |
| :--- | :--- |
| `order_id` | Unique order identifier |
| `customer_id` | Foreign key to `customers.csv` |
| `restaurant_id` | Foreign key to `restaurants.csv` |
| `order_ts` | Order timestamp stored in mixed formats (`YYYY-MM-DD HH:MM` and `DD/MM/YYYY HH:MM`) |
| `city` | Order city containing inconsistent casing, stray whitespace, and `"Bangalore"` variants |
| `items` | Number of items in the order |
| `order_value_inr` | Basket value in INR, including formatted text entries (e.g., `"INR 1,240"`) |
| `distance_km` | Delivery distance in kilometres from restaurant to customer |
| `prep_time_min` | Kitchen preparation time in minutes |
| `rider_load` | Number of active orders assigned to the rider |
| `weather` | Weather state (`clear`, `rain`, `heavy_rain`, or literal `"NA"`) |
| `payment_mode` | Payment method (`upi`, `card`, `cod`, `wallet`) |
| `promo_used` | Promotion indicator (`0` or `1`) |
| `delivery_time_min` | Target variable for Part B Stage 1 (ETA regression, minutes) |
| `cancelled` | Target variable for Part B Stages 2–3 (cancellation indicator, `0` or `1`) |
| `refund_issued` | Post-outcome refund flag (`0` or `1`); excluded from cancellation features to prevent leakage |

---

## Repository Structure

### Configuration & Containerization
* `README.md` — Project overview, data dictionary, architecture summary, and reproduction guide.
* `requirements.txt` — Pinned Python dependencies for training, RAG, testing, and API serving.
* `Dockerfile` — Container build definition exposing the FastAPI service on `0.0.0.0:8000`.
* `.dockerignore` / `.gitignore` — Build-context and Git exclusion rules (`chroma_store/`, caches, virtual environments).

### Data & Splits (`data/`)
* `data/generate_data.py` — Deterministic synthetic dataset generator (seed `2026`).
* `data/orders.csv`, `data/restaurants.csv`, `data/customers.csv` — Core transactional and entity tables (`240` restaurants, `1,800` customers).
* `data/train.csv`, `data/test.csv` — Stratified 80/20 cleaned splits preserving missing values and IQR outlier flags.
* `data/train_imputed.csv`, `data/test_imputed.csv` — Train-fit imputed splits (numeric medians and `weather` mode learned strictly on `train`).
* `data/anomaly_truth.csv`, `data/interactions.csv` — Ground-truth anomalies (`120` injected orders) and rating panel (`1`–`5`) for Part C.
* `data/tickets.csv`, `data/help_center.json`, `data/golden_set.json`, `data/oos_questions.json` — Support tickets (`600`), policy docs (`18`), retrieval evaluation set (`16`), and out-of-scope test set (`8`) for Part D.

### Source Code, Scripts & Prompts
* `src/cleaning.py` — Cleaning rules, post-cleaning assertions, IQR outlier flagging, and train-only imputation.
* `src/features.py` — Feature engineering (`build_features`) and preprocessing pipelines for training and serving parity.
* `scripts/partA_clean_and_audit.py` — Part A cleaning, splitting, imputation, NumPy/pandas parity checks, and hypothesis tests.
* `scripts/partB_eta.py`, `scripts/partB_cancel.py`, `scripts/partB_neural.py` — Part B ETA regression, cost-tuned cancellation risk + SHAP, and PyTorch `CancelMLP` challenger.
* `scripts/partC_customer_intelligence.py` — Part C K-Means/PCA customer segmentation, anomaly detection, and collaborative-filtering recommendations.
* `scripts/partD_build_index.py` — Builds and persists the local cosine ChromaDB index from `data/help_center.json`.
* `scripts/partD_run_eval.py` — Runs Part D ticket triage, retrieval comparison, threshold sweep, guardrails, and rubric evaluation.
* `scripts/partE_serve_and_audit.py` — Part E monitoring, drift, fairness, and audit workflow.
* `prompts/` — Prompt templates for zero-shot triage, few-shot triage, grounded RAG answering, and 5-dimension rubric judging.

### Serving, Guardrails, MLOps & Tests
* `app/main.py` — FastAPI service exposing health, metadata, ETA, cancellation-risk, and guarded support endpoints.
* `guardrails/input_guard.py`, `guardrails/output_guard.py` — Prompt-injection checks, harmful-content handling, PII masking, and URL allow-listing.
* `mlops/pipeline_gates.py` — Automated data-quality, model, and output release gates (non-zero exit on failure).
* `mlops/monitoring.py`, `mlops/drift.py` — Latency/telemetry tracking (`logs/predictions.jsonl`) and KS/PSI drift evaluation.
* `tests/api_checks.py` — Plain-Python assertion suite validating endpoints, `422` schema handling, parity, and guardrails.

### Models, Reports, Logs & Documentation
* `models/` — Saved artifacts: `eta_pipeline.joblib`, `cancel_pipeline.joblib`, `cancel_threshold.json`, and `cancel_mlp.pt`.
* `experiments/experiment_log.csv` — Part B Stage 1 experiment tracking table including `FINAL` test metrics.
* `reports/` — Stage-by-stage Markdown reports (`partA` through `partE`).
* `docs/` — `verification_log.md`, `model_card_eta.md`, `model_card_cancel_risk.md`, and `decisions.md`.
* `logs/` — `api_checks.txt` and `predictions.jsonl` (sanitized structured telemetry without raw PII).

---

## Quickstart & Reproduction

Run all commands from the repository root with `PYTHONPATH=.` and your virtual environment activated.

### 1. Environment Setup

```bash
python -m venv .venv
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt