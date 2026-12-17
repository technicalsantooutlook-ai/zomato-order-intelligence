"""Part B Stage 1: Delivery-time (ETA) regression.

Trains and compares Ridge, RandomForest, GradientBoosting, and XGBoost (if installed)
using 5-fold CV on data/train.csv, tunes the top model, evaluates once on data/test.csv,
logs experiments to experiments/experiment_log.csv, saves models/eta_pipeline.joblib,
and writes reports/partB_eta_model.md.

Run from repository root:
  PYTHONPATH=. python scripts/partB_eta.py
"""
from __future__ import annotations

from pathlib import Path
from importlib import import_module
import sys
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, RandomizedSearchCV, cross_validate
from sklearn.pipeline import Pipeline

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.features import TARGET_ETA, build_features, make_preprocessor

try:
    XGBRegressor = import_module("xgboost").XGBRegressor
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

RANDOM_SEED = 42


def _eval_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
    }


def main() -> None:
    Path("models").mkdir(parents=True, exist_ok=True)
    Path("experiments").mkdir(parents=True, exist_ok=True)
    Path("reports").mkdir(parents=True, exist_ok=True)

    train_raw = pd.read_csv("data/train.csv")
    test_raw = pd.read_csv("data/test.csv")

    X_train = build_features(train_raw)
    y_train = train_raw[TARGET_ETA].to_numpy(dtype=float)

    X_test = build_features(test_raw)
    y_test = test_raw[TARGET_ETA].to_numpy(dtype=float)

    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)

    candidates: dict[str, object] = {
        "Ridge": Ridge(alpha=1.0),
        "RandomForest": RandomForestRegressor(
            n_estimators=150, max_depth=14, min_samples_leaf=4,
            random_state=RANDOM_SEED, n_jobs=-1,
        ),
        "GradientBoosting": GradientBoostingRegressor(
            n_estimators=150, learning_rate=0.08, max_depth=4,
            random_state=RANDOM_SEED,
        ),
    }
    if HAS_XGB:
        candidates["XGBoost"] = XGBRegressor(
            n_estimators=200, learning_rate=0.06, max_depth=5,
            subsample=0.8, colsample_bytree=0.8,
            random_state=RANDOM_SEED, n_jobs=-1, verbosity=0,
        )

    scoring = {
        "mae": "neg_mean_absolute_error",
        "rmse": "neg_root_mean_squared_error",
        "r2": "r2",
    }

    exp_rows: list[dict] = []
    best_name = ""
    best_cv_mae = float("inf")

    for name, est in candidates.items():
        pipe = Pipeline([("prep", make_preprocessor(X_train)), ("model", est)])
        scores = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
        cv_mae = float(-scores["test_mae"].mean())
        cv_rmse = float(-scores["test_rmse"].mean())
        cv_r2 = float(scores["test_r2"].mean())
        print(f"[CV] {name:18s} | MAE={cv_mae:.3f} | RMSE={cv_rmse:.3f} | R2={cv_r2:.4f}")

        exp_rows.append({
            "run": name,
            "split": "5-fold CV",
            "mae": round(cv_mae, 4),
            "rmse": round(cv_rmse, 4),
            "r2": round(cv_r2, 4),
            "notes": "Baseline candidate",
        })
        if cv_mae < best_cv_mae:
            best_cv_mae = cv_mae
            best_name = name

    # Tune the winning model family with RandomizedSearchCV
    print(f"\nTuning winner: {best_name} ...")
    base_pipe = Pipeline([("prep", make_preprocessor(X_train)), ("model", candidates[best_name])])

    if best_name == "XGBoost":
        param_dist = {
            "model__n_estimators": [150, 250, 350],
            "model__max_depth": [3, 4, 5, 6],
            "model__learning_rate": [0.03, 0.05, 0.08],
            "model__subsample": [0.7, 0.85, 1.0],
        }
    elif best_name == "GradientBoosting":
        param_dist = {
            "model__n_estimators": [120, 200, 300],
            "model__max_depth": [3, 4, 5],
            "model__learning_rate": [0.03, 0.05, 0.08, 0.1],
        }
    elif best_name == "RandomForest":
        param_dist = {
            "model__n_estimators": [150, 250],
            "model__max_depth": [10, 14, 18, None],
            "model__min_samples_leaf": [2, 4, 6],
        }
    else:
        param_dist = {"model__alpha": [0.1, 1.0, 5.0, 10.0, 50.0]}

    search = RandomizedSearchCV(
        base_pipe,
        param_distributions=param_dist,
        n_iter=min(10, int(np.prod([len(v) for v in param_dist.values()]))),
        scoring="neg_mean_absolute_error",
        cv=cv,
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    search.fit(X_train, y_train)
    best_pipe = search.best_estimator_

    # Final single evaluation on held-out test set
    test_preds = best_pipe.predict(X_test)
    test_metrics = _eval_metrics(y_test, test_preds)
    tuned_cv_mae = float(-search.best_score_)

    print(f"[TUNED CV] {best_name} | Best MAE={tuned_cv_mae:.3f} | Params={search.best_params_}")
    print(
        f"[FINAL TEST] {best_name} | MAE={test_metrics['mae']:.3f} | "
        f"RMSE={test_metrics['rmse']:.3f} | R2={test_metrics['r2']:.4f}"
    )

    exp_rows.append({
        "run": f"{best_name}_tuned",
        "split": "5-fold CV",
        "mae": round(tuned_cv_mae, 4),
        "rmse": "",
        "r2": "",
        "notes": f"RandomizedSearchCV best params: {search.best_params_}",
    })
    exp_rows.append({
        "run": "FINAL",
        "split": "test (20% held-out)",
        "mae": round(test_metrics["mae"], 4),
        "rmse": round(test_metrics["rmse"], 4),
        "r2": round(test_metrics["r2"], 4),
        "notes": f"Tuned {best_name} saved to models/eta_pipeline.joblib",
    })

    pd.DataFrame(exp_rows).to_csv("experiments/experiment_log.csv", index=False)

    # Save model pipeline
    model_path = Path("models/eta_pipeline.joblib")
    joblib.dump(best_pipe, model_path)
    model_size_mb = model_path.stat().st_size / (1024 * 1024)
    print(f"Saved {model_path} ({model_size_mb:.2f} MB)")

    # Segment error analysis on test set
    eval_df = test_raw[["city", "weather"]].copy()
    eval_df["weather"] = eval_df["weather"].fillna("missing")
    eval_df["abs_err"] = np.abs(y_test - test_preds)
    city_err = eval_df.groupby("city", as_index=False).agg(
        count=("abs_err", "count"), mae=("abs_err", "mean")
    )
    weather_err = eval_df.groupby("weather", as_index=False).agg(
        count=("abs_err", "count"), mae=("abs_err", "mean")
    )

    # Write report
    lines = [
        "# Part B Stage 1 — Delivery-Time (ETA) Regression",
        "",
        "## Model Comparison (5-Fold CV on `data/train.csv`)",
        "",
        "| Run | Split | MAE (min) | RMSE (min) | R² | Notes |",
        "| :--- | :--- | ---: | ---: | ---: | :--- |",
    ]
    for r in exp_rows:
        lines.append(
            f"| {r['run']} | {r['split']} | {r['mae']} | {r['rmse']} | {r['r2']} | {r['notes']} |"
        )

    lines.extend([
        "",
        "## Tuned Final Model",
        f"- **Selected model:** `{best_name}` (`{model_path}`, {model_size_mb:.2f} MB)",
        f"- **Best CV params:** `{search.best_params_}`",
        f"- **Held-out test MAE:** `{test_metrics['mae']:.3f}` min | **RMSE:** `{test_metrics['rmse']:.3f}` min | **R²:** `{test_metrics['r2']:.4f}`",
        "",
        "## Segment Error Analysis (Held-Out Test Set)",
        "",
        "### By City",
        "| City | Orders | MAE (min) |",
        "| :--- | ---: | ---: |",
    ])
    for _, r in city_err.iterrows():
        lines.append(f"| {r['city']} | {int(r['count'])} | {r['mae']:.3f} |")

    lines.extend([
        "",
        "### By Weather",
        "| Weather | Orders | MAE (min) |",
        "| :--- | ---: | ---: |",
    ])
    for _, r in weather_err.iterrows():
        lines.append(f"| {r['weather']} | {int(r['count'])} | {r['mae']:.3f} |")

    Path("reports/partB_eta_model.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Wrote reports/partB_eta_model.md and experiments/experiment_log.csv")


if __name__ == "__main__":
    main()