# Architecture & Engineering Decisions Log

## 1. Tabular Serving Pipeline Over Neural Challenger (`cancel_v1`)
- **Decision:** Serve `models/cancel_pipeline.joblib` with an externalized threshold (`models/cancel_threshold.json`) at `/predict/cancel-risk`, keeping `models/cancel_mlp.pt` as a documented Part B challenger.
- **Rationale:** Deterministic preprocessing parity, low CPU inference latency (~20 ms), simpler artifact packaging, and transparent feature importances (`reports/partB_cancel_risk.md`, `reports/partB_neural_challenger.md`).

## 2. Dedicated Imputed Splits & Schema Parity
- **Decision:** Persist both raw (`data/train.csv`, `data/test.csv`) and imputed (`data/train_imputed.csv`, `data/test_imputed.csv`) splits alongside `models/eta_pipeline.joblib` and `models/cancel_pipeline.joblib`.
- **Rationale:** Ensures reproducible offline evaluation and strict train-to-serve feature parity without data leakage.

## 3. Library-First Drift Module (`mlops/drift.py`)
- **Decision:** Implement `compute_psi`, `weather_psi`, `drift_flag`, `build_shifted_test`, and `evaluate_drift` as importable functions validated against `data/test.csv` (2,392 rows) and a seeded shift (`seed=42`).
- **Rationale:** Allows both programmatic release-gate checks and reproducible Markdown verification logs (`docs/verification_log.md`).

## 4. Structured JSONL Prediction Logging
- **Decision:** Log every inference call to `logs/predictions.jsonl` with UTC timestamp, `model_version`, `endpoint`, `prediction`, `confidence`, and `latency_ms`.
- **Rationale:** Enables lightweight post-hoc latency percentile calculation (`p50=20.643 ms`, `p95=23.579 ms`) and auditability without storing raw PII.

## 5. Git History & Audit Transparency
- **Decision:** Reworded short/duplicate commit messages on `main` while preserving original author dates (never backdating commits).
- **Rationale:** All commit subjects meet the >= 5-word standard; the author-date vs. committer-date split from rebasing is documented transparently in `docs/verification_log.md` and `reports/partE_serving_and_responsible_ai.md`.
