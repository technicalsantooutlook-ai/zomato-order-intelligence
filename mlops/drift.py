"""KS and PSI drift detectors for numeric inputs and weather categories."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

NUMERIC_INPUTS = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "promo_used",
]
NON_MODEL_FEATURES = {"prep_time_min", "rider_load"}


def compute_psi(expected: np.ndarray, actual: np.ndarray, n_bins: int = 10, eps: float = 1e-4) -> tuple[float, int]:
    ref = np.asarray(expected, dtype=float)
    cur = np.asarray(actual, dtype=float)
    ref = ref[~np.isnan(ref)]
    cur = cur[~np.isnan(cur)]
    if ref.size == 0 or cur.size == 0:
        return 0.0, 0

    quantiles = np.linspace(0.0, 100.0, n_bins + 1)
    edges = np.unique(np.percentile(ref, quantiles))
    bins_used = max(len(edges) - 1, 1)
    if len(edges) <= 1:
        return 0.0, 1

    exp_counts, _ = np.histogram(ref, bins=edges)
    act_counts, _ = np.histogram(cur, bins=edges)

    exp_shares = (exp_counts + eps) / (exp_counts.sum() + eps * bins_used)
    act_shares = (act_counts + eps) / (act_counts.sum() + eps * bins_used)
    psi = float(np.sum((act_shares - exp_shares) * np.log(act_shares / exp_shares)))
    return psi, bins_used


def weather_psi(ref_series: pd.Series, cur_series: pd.Series, eps: float = 1e-4) -> float:
    cats = ["clear", "rain", "heavy_rain", "missing"]
    ref_cat = ref_series.fillna("missing").astype(str)
    cur_cat = cur_series.fillna("missing").astype(str)

    exp_c = np.array([(ref_cat == c).sum() for c in cats], dtype=float)
    act_c = np.array([(cur_cat == c).sum() for c in cats], dtype=float)

    exp_p = (exp_c + eps) / (exp_c.sum() + eps * len(cats))
    act_p = (act_c + eps) / (act_c.sum() + eps * len(cats))
    return float(np.sum((act_p - exp_p) * np.log(act_p / exp_p)))


def drift_flag(psi: float) -> str:
    if psi < 0.10:
        return "no drift"
    if psi <= 0.20:
        return "monitor"
    return "significant drift"


def build_shifted_test(test_df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    shifted = test_df.copy()
    shifted["distance_km"] = shifted["distance_km"] + 4.0

    weather_norm = shifted["weather"].fillna("missing").astype(str)
    target_count = int(round(0.25 * len(shifted)))
    current_heavy = int((weather_norm == "heavy_rain").sum())
    needed = max(target_count - current_heavy, 0)

    candidates = weather_norm.index[weather_norm != "heavy_rain"].to_numpy()
    if needed > 0 and len(candidates) > 0:
        chosen = rng.choice(candidates, size=min(needed, len(candidates)), replace=False)
        weather_norm.loc[chosen] = "heavy_rain"
    shifted["weather"] = weather_norm
    return shifted


def evaluate_drift(ref_df: pd.DataFrame, cur_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in NUMERIC_INPUTS:
        ref_vals = ref_df[col].dropna().to_numpy(dtype=float)
        cur_vals = cur_df[col].dropna().to_numpy(dtype=float)
        ks_stat, ks_p = ks_2samp(ref_vals, cur_vals)
        psi, bins_used = compute_psi(ref_vals, cur_vals)
        rows.append(
            {
                "feature": col,
                "role": "not a model feature" if col in NON_MODEL_FEATURES else "model feature",
                "bins_used": bins_used,
                "ks_stat": round(float(ks_stat), 4),
                "ks_p": float(ks_p),
                "psi": round(psi, 4),
                "status": drift_flag(psi),
            }
        )
    w_psi = weather_psi(ref_df["weather"], cur_df["weather"])
    rows.append(
        {
            "feature": "weather",
            "role": "model feature",
            "bins_used": 4,
            "ks_stat": np.nan,
            "ks_p": np.nan,
            "psi": round(w_psi, 4),
            "status": drift_flag(w_psi),
        }
    )
    return pd.DataFrame(rows)