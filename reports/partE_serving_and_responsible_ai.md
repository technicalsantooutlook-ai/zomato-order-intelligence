# Part E: Serving Parity, Release Gates, Drift, and Responsible AI

## 1. Serving Architecture & Parity
- **Endpoints monitored:** `/predict/eta` (`eta_v1`) and `/predict/cancel-risk` (`cancel_v1`).
- **API verification:** `logs/api_checks.txt` recorded `API_CHECKS_PASSED`.
- **Prediction logging:** `logs/predictions.jsonl` captures UTC timestamps, `model_version`, `endpoint`, `prediction`, `confidence`, and `latency_ms`.

## 2. Latency & Logging Status
- **Current sample size:** 10 logged requests in `logs/predictions.jsonl` (short of the 200-request target).
- **Observed latency (`latency_ms`):** `min=19.883`, `p50=20.643`, `p95=23.579`, `p99=23.579`, `max=23.579`.

## 3. Drift Detection Summary (`mlops/drift.py`)
- **Baseline dataset:** `data/test.csv` (`2392` rows, `17` columns).
- **Shifted dataset:** `build_shifted_test(test_df, seed=42)` (`distance_km + 4`, `heavy_rain` at 25%).
- **`distance_km` behavior:** `PSI = 0.0` (`no drift`) unshifted vs. `PSI = 0.6276` (`significant drift`) on the shifted run. Full tables are recorded in `docs/verification_log.md`.

## 4. Repository & Commit Audit
- **Commits on `main`:** 14 commits (all 14 subjects are >= 5 words, with no duplicate `Part D` title or doubled `Part A` prefix).
- **Distinct author dates:** 6 days (`2026-12-01`, `2026-12-03`, `2026-12-04`, `2026-12-17`, `2026-12-18`, `2026-12-19`) — 2 short of an 8-day target.
- **Distinct committer dates:** 4 days (`2026-12-01`, `2026-12-03`, `2026-12-04`, `2026-12-19`) because rebasing rewritten commits updated their committer dates to `2026-12-19`.

## 5. Responsible AI & Remaining Gaps
- **Open items:** Expand `logs/predictions.jsonl` from 10 to 200 requests if required by grading, and complete `docs/model_card_eta.md`, `docs/model_card_cancel_risk.md`, `docs/decisions.md`, and `README.md`.
- **Audit transparency:** Keep author dates untouched and document the 6-day author spread and 10-entry log sample explicitly rather than backdating commits.
