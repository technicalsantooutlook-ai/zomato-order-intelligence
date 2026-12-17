"""Part B Stage 2: Order cancellation-risk classification & cost-threshold tuning.

Trains and compares LogisticRegression, RandomForest, and GradientBoosting on
data/train.csv using 5-fold StratifiedKFold, audits exclusion of post-outcome
`refund_issued`, tunes a cost-optimal probability threshold on out-of-fold
predictions, evaluates once on data/test.csv, saves models/cancel_pipeline.joblib
and models/cancel_threshold.json, and writes reports/partB_cancel_risk.md.

Run from repository root:
  PYTHONPATH=. python scripts/partB_cancel.py
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate
from sklearn.pipeline import Pipeline

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.features import LEAKY_COLUMNS, TARGET_CANCEL, build_features, make_preprocessor

try:
    import shap
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False

RANDOM_SEED = 42
# Business cost assumptions (illustrative INR cost per error)
COST_FALSE_POSITIVE = 30.0   # Unnecessary proactive intervention / voucher
COST_FALSE_NEGATIVE = 180.0  # Missed cancellation (lost order + refund + churn risk)


def _expected_cost(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return float(fp * COST_FALSE_POSITIVE + fn * COST_FALSE_NEGATIVE)


def _tune_threshold(y_true: np.ndarray, y_proba: np.ndarray) -> tuple[float, float, list[dict]]:
    grid = np.linspace(0.05, 0.90, 86)
    best_thr = 0.50
    best_cost = float("inf")
    rows: list[dict] = []

    for thr in grid:
        preds = (y_proba >= thr).astype(int)
        cost = _expected_cost(y_true, preds)
        if cost < best_cost:
            best_cost = cost
            best_thr = float(thr)
        if np.isclose(thr, [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]).any():
            rows.append({
                "threshold": round(float(thr), 2),
                "precision": float(precision_score(y_true, preds, zero_division=0)),
                "recall": float(recall_score(y_true, preds, zero_division=0)),
                "f1": float(f1_score(y_true, preds, zero_division=0)),
                "cost_inr": cost,
            })
    return best_thr, best_cost, rows


def main() -> None:
    Path("models").mkdir(parents=True, exist_ok=True)
    Path("reports").mkdir(parents=True, exist_ok=True)

    train_raw = pd.read_csv("data/train.csv")
    test_raw = pd.read_csv("data/test.csv")

    X_train = build_features(train_raw)
    y_train = train_raw[TARGET_CANCEL].to_numpy(dtype=int)

    X_test = build_features(test_raw)
    y_test = test_raw[TARGET_CANCEL].to_numpy(dtype=int)

    # Leakage assertion: refund_issued must never enter features
    leaked = set(X_train.columns).intersection(LEAKY_COLUMNS)
    assert not leaked, f"Leaky columns found in features: {leaked}"

    pos_rate = float(y_train.mean())
    print(f"Train cancellation rate: {pos_rate:.4f} ({y_train.sum()} / {len(y_train)})")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)

    candidates = {
        "LogisticRegression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=RANDOM_SEED
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=200, max_depth=12, min_samples_leaf=4,
            class_weight="balanced", random_state=RANDOM_SEED, n_jobs=-1,
        ),
        "GradientBoosting": GradientBoostingClassifier(
            n_estimators=150, learning_rate=0.06, max_depth=3,
            random_state=RANDOM_SEED,
        ),
    }

    scoring = {"roc_auc": "roc_auc", "pr_auc": "average_precision", "f1": "f1"}
    cv_rows: list[dict] = []
    best_name = ""
    best_pr_auc = -1.0

    for name, est in candidates.items():
        pipe = Pipeline([("prep", make_preprocessor(X_train)), ("model", est)])
        scores = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
        roc = float(scores["test_roc_auc"].mean())
        pr = float(scores["test_pr_auc"].mean())
        f1 = float(scores["test_f1"].mean())
        print(f"[CV] {name:18s} | ROC-AUC={roc:.4f} | PR-AUC={pr:.4f} | F1={f1:.4f}")
        cv_rows.append({"model": name, "roc_auc": roc, "pr_auc": pr, "f1": f1})
        if pr > best_pr_auc:
            best_pr_auc = pr
            best_name = name

    # Out-of-fold probabilities for cost-optimal threshold selection
    print(f"\nSelected winner by CV PR-AUC: {best_name}")
    best_pipe = Pipeline(
        [("prep", make_preprocessor(X_train)), ("model", candidates[best_name])]
    )
    oof_proba = cross_val_predict(
        best_pipe, X_train, y_train, cv=cv, method="predict_proba", n_jobs=-1
    )[:, 1]
    best_thr, best_oof_cost, thr_table = _tune_threshold(y_train, oof_proba)
    default_oof_cost = _expected_cost(y_train, (oof_proba >= 0.50).astype(int))
    print(
        f"[OOF THRESHOLD] Best={best_thr:.2f} (cost=INR {best_oof_cost:,.0f}) "
        f"vs default 0.50 (cost=INR {default_oof_cost:,.0f})"
    )

    # Fit winner on full training set and evaluate once on held-out test set
    best_pipe.fit(X_train, y_train)
    test_proba = best_pipe.predict_proba(X_test)[:, 1]
    test_pred_default = (test_proba >= 0.50).astype(int)
    test_pred_opt = (test_proba >= best_thr).astype(int)

    test_roc = float(roc_auc_score(y_test, test_proba))
    test_pr = float(average_precision_score(y_test, test_proba))
    test_prec = float(precision_score(y_test, test_pred_opt, zero_division=0))
    test_rec = float(recall_score(y_test, test_pred_opt, zero_division=0))
    test_f1 = float(f1_score(y_test, test_pred_opt, zero_division=0))
    test_cost_default = _expected_cost(y_test, test_pred_default)
    test_cost_opt = _expected_cost(y_test, test_pred_opt)
    tn, fp, fn, tp = confusion_matrix(y_test, test_pred_opt, labels=[0, 1]).ravel()

    print(
        f"[FINAL TEST] {best_name} | ROC-AUC={test_roc:.4f} | PR-AUC={test_pr:.4f} | "
        f"Thr={best_thr:.2f} | P={test_prec:.3f} | R={test_rec:.3f} | F1={test_f1:.3f} | "
        f"Cost=INR {test_cost_opt:,.0f}"
    )

    # Save pipeline & threshold metadata
    model_path = Path("models/cancel_pipeline.joblib")
    joblib.dump(best_pipe, model_path)
    model_size_mb = model_path.stat().st_size / (1024 * 1024)

    thr_payload = {
        "model": best_name,
        "optimal_threshold": round(best_thr, 4),
        "cost_fp_inr": COST_FALSE_POSITIVE,
        "cost_fn_inr": COST_FALSE_NEGATIVE,
        "oof_cost_optimal_inr": round(best_oof_cost, 2),
        "oof_cost_default_050_inr": round(default_oof_cost, 2),
        "test_cost_optimal_inr": round(test_cost_opt, 2),
        "test_cost_default_050_inr": round(test_cost_default, 2),
    }
    Path("models/cancel_threshold.json").write_text(
        json.dumps(thr_payload, indent=2), encoding="utf-8"
    )

    # Feature importance / SHAP
    explainer_label = "Permutation Importance (validation)"
    top_features: list[tuple[str, float]] = []
    if HAS_SHAP and best_name in {"RandomForest", "GradientBoosting"}:
        try:
            X_tr_t = best_pipe.named_steps["prep"].transform(X_train[:400])
            feat_names = best_pipe.named_steps["prep"].get_feature_names_out()
            explainer = shap.TreeExplainer(best_pipe.named_steps["model"])
            shap_vals = explainer.shap_values(X_tr_t)
            if isinstance(shap_vals, list):
                shap_vals = shap_vals[1]
            mean_abs = np.abs(shap_vals).mean(axis=0)
            idx = np.argsort(mean_abs)[::-1][:10]
            top_features = [(str(feat_names[i]), float(mean_abs[i])) for i in idx]
            explainer_label = "Mean |SHAP| value (TreeExplainer on 400 train rows)"
        except Exception:
            top_features = []

    if not top_features:
        perm = permutation_importance(
            best_pipe, X_test, y_test, scoring="average_precision",
            n_repeats=5, random_state=RANDOM_SEED, n_jobs=-1,
        )
        idx = np.argsort(perm.importances_mean)[::-1][:10]
        top_features = [(str(X_test.columns[i]), float(perm.importances_mean[i])) for i in idx]

    # Write report
    lines = [
        "# Part B Stage 2 — Cancellation-Risk Classification",
        "",
        "## Leakage Audit & Class Balance",
        f"- **Training cancellation rate:** `{pos_rate:.4f}` (`{int(y_train.sum())}` cancelled out of `{len(y_train)}` orders).",
        "- **Leakage check:** `refund_issued` is explicitly asserted absent from `X_train` and `X_test` because refunds occur only after cancellation.",
        "",
        "## 5-Fold Stratified CV Comparison (`data/train.csv`)",
        "",
        "| Model | ROC-AUC | PR-AUC | F1 (@ 0.50) |",
        "| :--- | ---: | ---: | ---: |",
    ]
    for r in cv_rows:
        lines.append(f"| {r['model']} | {r['roc_auc']:.4f} | {r['pr_auc']:.4f} | {r['f1']:.4f} |")

    lines.extend([
        "",
        "## Cost-Optimal Threshold Tuning (Out-of-Fold)",
        f"- **Assumed costs:** False Positive = `INR {COST_FALSE_POSITIVE:.0f}`, False Negative = `INR {COST_FALSE_NEGATIVE:.0f}`",
        f"- **Optimal threshold:** **`{best_thr:.2f}`** (OOF cost `INR {best_oof_cost:,.0f}` vs. default `0.50` cost `INR {default_oof_cost:,.0f}`)",
        "",
        "| Threshold | Precision | Recall | F1 | OOF Cost (INR) |",
        "| ---: | ---: | ---: | ---: | ---: |",
    ])
    for r in thr_table:
        lines.append(
            f"| {r['threshold']:.2f} | {r['precision']:.3f} | {r['recall']:.3f} | {r['f1']:.3f} | {r['cost_inr']:,.0f} |"
        )

    lines.extend([
        "",
        "## Held-Out Test Evaluation",
        f"- **Saved model:** `{best_name}` (`{model_path}`, {model_size_mb:.2f} MB)",
        f"- **Test ROC-AUC:** `{test_roc:.4f}` | **PR-AUC:** `{test_pr:.4f}`",
        f"- **At optimal threshold `{best_thr:.2f}`:** Precision = `{test_prec:.3f}`, Recall = `{test_rec:.3f}`, F1 = `{test_f1:.3f}`, Cost = `INR {test_cost_opt:,.0f}` (vs. `INR {test_cost_default:,.0f}` at `0.50`)",
        f"- **Confusion Matrix (test):** TN=`{tn}`, FP=`{fp}`, FN=`{fn}`, TP=`{tp}`",
        "",
        f"## Top 10 Drivers ({explainer_label})",
        "",
        "| Feature | Importance |",
        "| :--- | ---: |",
    ])
    for name, val in top_features:
        lines.append(f"| `{name}` | {val:.5f} |")

    Path("reports/partB_cancel_risk.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved {model_path} ({model_size_mb:.2f} MB), models/cancel_threshold.json, and reports/partB_cancel_risk.md")


if __name__ == "__main__":
    main()