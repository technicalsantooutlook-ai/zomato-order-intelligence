"""Shared feature engineering and preprocessing pipelines for Part B and Part E."""
from __future__ import annotations

from pathlib import Path
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT_DIR = Path(__file__).resolve().parent.parent

NUMERIC_FEATURES = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "promo_used",
    "is_value_outlier",
    "restaurant_freq",
    "order_hour",
    "order_dayofweek",
    "is_weekend",
    "is_peak_meal_hour",
    "rating",
    "avg_prep_min",
    "price_tier",
    "monthly_orders",
    "avg_order_value_inr",
    "promo_share",
    "late_night_share",
]

CATEGORICAL_FEATURES = [
    "city",
    "weather",
    "payment_mode",
    "cuisine",
]

TARGET_ETA = "delivery_time_min"
TARGET_CANCEL = "cancelled"
LEAKY_COLUMNS = {"refund_issued"}


def _normalize_id_series(series: pd.Series) -> pd.Series:
    """Normalize IDs to canonical string tokens so int/str CSV sources merge cleanly."""
    def _fmt(val: object) -> str:
        if pd.isna(val):
            return ""
        if isinstance(val, float) and val.is_integer():
            return str(int(val))
        text = str(val).strip()
        return text[:-2] if text.endswith(".0") else text

    return series.map(_fmt)


def load_reference_tables(
    restaurants_path: str | Path = ROOT_DIR / "data" / "restaurants.csv",
    customers_path: str | Path = ROOT_DIR / "data" / "customers.csv",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load restaurant and customer lookup tables without duplicate city columns."""
    restaurants_df = pd.read_csv(restaurants_path)
    if "restaurant_id" in restaurants_df.columns:
        restaurants_df["restaurant_id"] = _normalize_id_series(restaurants_df["restaurant_id"])

    customers_df = pd.read_csv(customers_path).drop(columns=["city"], errors="ignore")
    if "customer_id" in customers_df.columns:
        customers_df["customer_id"] = _normalize_id_series(customers_df["customer_id"])

    return restaurants_df, customers_df


def build_features(
    df: pd.DataFrame,
    restaurants_df: pd.DataFrame | None = None,
    customers_df: pd.DataFrame | None = None,
    freq_counts: dict[str, int | float] | None = None,
) -> pd.DataFrame:
    """Create order-time, frequency, restaurant, and customer features without leakage."""
    out = df.copy()

    if "order_ts" in out.columns:
        ts = pd.to_datetime(out["order_ts"], errors="raise")
        out["order_hour"] = ts.dt.hour.astype(int)
        out["order_dayofweek"] = ts.dt.dayofweek.astype(int)
    else:
        out["order_hour"] = out.get("order_hour", 12)
        out["order_dayofweek"] = out.get("order_dayofweek", 2)

    order_dayofweek = pd.Series(out["order_dayofweek"], index=out.index)
    order_hour = pd.Series(out["order_hour"], index=out.index)
    out["is_weekend"] = (order_dayofweek >= 5).astype(int)
    out["is_peak_meal_hour"] = (
        order_hour.between(12, 14) | order_hour.between(19, 22)
    ).astype(int)

    if "is_value_outlier" not in out.columns:
        out["is_value_outlier"] = 0

    if "restaurant_id" in out.columns:
        out["restaurant_id"] = _normalize_id_series(out["restaurant_id"])
        raw_counts = freq_counts or {}
        norm_counts = {
            _normalize_id_series(pd.Series([k])).iloc[0]: v
            for k, v in raw_counts.items()
        }
        out["restaurant_freq"] = (
            out["restaurant_id"].map(norm_counts).fillna(0.0).astype(float)
        )
    elif "restaurant_freq" not in out.columns:
        out["restaurant_freq"] = 0.0

    if restaurants_df is None or customers_df is None:
        loaded_rest, loaded_cust = load_reference_tables()
        restaurants_df = restaurants_df if restaurants_df is not None else loaded_rest
        customers_df = customers_df if customers_df is not None else loaded_cust

    if "restaurant_id" in out.columns and "restaurant_id" in restaurants_df.columns:
        rest_clean = restaurants_df.copy()
        rest_clean["restaurant_id"] = _normalize_id_series(rest_clean["restaurant_id"])
        overlap_cols = [
            c for c in rest_clean.columns if c in out.columns and c != "restaurant_id"
        ]
        if overlap_cols:
            rest_clean = rest_clean.drop(columns=overlap_cols)
        out = out.merge(
            rest_clean,
            on="restaurant_id",
            how="left",
            suffixes=("", "_rest"),
        )

    if "customer_id" in out.columns and "customer_id" in customers_df.columns:
        out["customer_id"] = _normalize_id_series(out["customer_id"])
        cust_clean = customers_df.drop(columns=["city"], errors="ignore").copy()
        cust_clean["customer_id"] = _normalize_id_series(cust_clean["customer_id"])
        overlap_cols = [
            c for c in cust_clean.columns if c in out.columns and c != "customer_id"
        ]
        if overlap_cols:
            cust_clean = cust_clean.drop(columns=overlap_cols)
        out = out.merge(
            cust_clean,
            on="customer_id",
            how="left",
            suffixes=("", "_cust"),
        )

    num_cols = [c for c in NUMERIC_FEATURES if c in out.columns]
    cat_cols = [c for c in CATEGORICAL_FEATURES if c in out.columns]
    return out[num_cols + cat_cols].copy()


def make_preprocessor(df_features: pd.DataFrame) -> ColumnTransformer:
    """Build fold-safe imputation + scaling/one-hot transformer for tabular models."""
    num_cols = [c for c in NUMERIC_FEATURES if c in df_features.columns]
    cat_cols = [c for c in CATEGORICAL_FEATURES if c in df_features.columns]

    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, num_cols),
            ("cat", categorical_pipe, cat_cols),
        ],
        remainder="drop",
    )