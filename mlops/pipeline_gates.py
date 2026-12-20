"""Pre-release data, model, and output quality gates."""
from __future__ import annotations

from dataclasses import dataclass
import sys
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, root_mean_squared_error


@dataclass
class GateResult:
    name: str
    passed: bool
    reasons: list[str]


def data_quality_gate(
    train_df: pd.DataFrame,
    eta_pipeline,
    expected_feature_count: int,
    target_col: str = "cancelled",
    min_minority_share: float = 0.05,
) -> GateResult:
    reasons: list[str] = []
    if target_col not in train_df.columns:
        return GateResult("data_quality", False, [f"Missing target column '{target_col}'"])

    y = train_df[target_col]
    unique_vals = set(y.dropna().unique().tolist())
    if not unique_vals.issubset({0, 1, False, True}):
        reasons.append(f"Target '{target_col}' is not binary: {sorted(unique_vals)}")

    minority_share = float(np.mean(y == 1))
    if minority_share < min_minority_share:
        reasons.append(f"Minority share {minority_share:.4f} < {min_minority_share:.4f}")

    X = train_df.drop(columns=[target_col])
    first_step = next(iter(eta_pipeline.named_steps.values()))
    X_feat = first_step.transform(X) if hasattr(first_step, "transform") else X

    if X_feat.shape[1] != expected_feature_count:
        reasons.append(f"Feature count {X_feat.shape[1]} != expected {expected_feature_count}")

    # Check imputed matrix (all steps before final estimator if present)
    steps = list(eta_pipeline.named_steps.values())
    X_proc = X
    for step in steps[:-1]:
        X_proc = step.transform(X_proc)
    arr = np.asarray(X_proc, dtype=float) if np.issubdtype(np.asarray(X_proc).dtype, np.number) else None
    if arr is not None and np.isnan(arr).any():
        reasons.append("NaN values remain after pipeline imputation")

    for col in X.columns:
        if X[col].nunique(dropna=False) <= 1:
            reasons.append(f"Constant feature detected: '{col}'")

    return GateResult("data_quality", len(reasons) == 0, reasons or ["OK"])


def model_gate(
    test_df: pd.DataFrame,
    eta_pipeline,
    cancel_pipeline,
    eta_target: str = "delivery_time_min",
    cancel_target: str = "cancelled",
) -> GateResult:
    reasons: list[str] = []
    X_test = test_df.drop(columns=[c for c in [eta_target, cancel_target] if c in test_df.columns])

    y_eta = test_df[eta_target].to_numpy(dtype=float)
    pred_eta = eta_pipeline.predict(X_test)
    baseline_pred = np.full_like(y_eta, float(np.mean(y_eta)))
    rmse = root_mean_squared_error(y_eta, pred_eta)
    base_rmse = root_mean_squared_error(y_eta, baseline_pred)
    if rmse > 0.70 * base_rmse:
        reasons.append(f"ETA RMSE {rmse:.3f} not >=30% below baseline {base_rmse:.3f}")

    y_cancel = test_df[cancel_target].to_numpy(dtype=int)
    probs = cancel_pipeline.predict_proba(X_test)[:, 1]
    if np.isnan(probs).any():
        reasons.append("Cancel-risk probabilities contain NaN")
    pr_auc = average_precision_score(y_cancel, probs)
    pos_rate = float(np.mean(y_cancel))
    if pr_auc < 2.0 * pos_rate:
        reasons.append(f"PR-AUC {pr_auc:.4f} < 2x positive rate {2.0 * pos_rate:.4f}")

    return GateResult("model_gate", len(reasons) == 0, reasons or ["OK"])


def output_gate(
    test_df: pd.DataFrame,
    eta_pipeline,
    cancel_pipeline,
    threshold: float = 0.50,
) -> GateResult:
    reasons: list[str] = []
    eta_preds = eta_pipeline.predict(test_df)
    if np.any(eta_preds <= 0):
        reasons.append("ETA predictions contain non-positive values")

    probs = cancel_pipeline.predict_proba(test_df)[:, 1]
    labels = (probs >= threshold).astype(int)
    if not set(np.unique(labels)).issubset({0, 1}):
        reasons.append("Cancel-risk labels contain values outside {0, 1}")

    return GateResult("output_gate", len(reasons) == 0, reasons or ["OK"])


def main() -> int:
    train_path = sys.argv[1] if len(sys.argv) > 1 else "data/train.csv"
    expected_features = int(sys.argv[2]) if len(sys.argv) > 2 else 23

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv("data/test.csv")
    eta_pipe = joblib.load("models/eta_pipeline.joblib")
    cancel_pipe = joblib.load("models/cancel_pipeline.joblib")

    results = [
        data_quality_gate(train_df, eta_pipe, expected_feature_count=expected_features),
        model_gate(test_df, eta_pipe, cancel_pipe),
        output_gate(test_df, eta_pipe, cancel_pipe),
    ]
    all_ok = True
    for res in results:
        status = "PASS" if res.passed else "FAIL"
        print(f"[{status}] {res.name}: {'; '.join(res.reasons)}")
        if not res.passed:
            all_ok = False
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
