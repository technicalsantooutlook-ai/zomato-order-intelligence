"""Shared feature engineering and preprocessing pipelines for Part B."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC_FEATURES = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "promo_used",
    "is_value_outlier",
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


def load_reference_tables(
    restaurants_path: str = "data/restaurants.csv",
    customers_path: str = "data/customers.csv",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load restaurant and customer lookup tables without duplicate city columns."""
    restaurants_df = pd.read_csv(restaurants_path)
    customers_df = pd.read_csv(customers_path).drop(columns=["city"], errors="ignore")
    return restaurants_df, customers_df


def build_features(
    df: pd.DataFrame,
    restaurants_df: pd.DataFrame | None = None,
    customers_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Create order-time, restaurant, and customer features without target leakage."""
    out = df.copy()

    ts = pd.to_datetime(out["order_ts"], errors="raise")
    out["order_hour"] = ts.dt.hour.astype(int)
    out["order_dayofweek"] = ts.dt.dayofweek.astype(int)
    out["is_weekend"] = (out["order_dayofweek"] >= 5).astype(int)
    out["is_peak_meal_hour"] = (
        out["order_hour"].between(12, 14) | out["order_hour"].between(19, 22)
    ).astype(int)

    if "is_value_outlier" not in out.columns:
        out["is_value_outlier"] = 0

    if restaurants_df is None or customers_df is None:
        loaded_rest, loaded_cust = load_reference_tables()
        restaurants_df = restaurants_df if restaurants_df is not None else loaded_rest
        customers_df = customers_df if customers_df is not None else loaded_cust

    cust_clean = customers_df.drop(columns=["city"], errors="ignore")

    out = out.merge(
        restaurants_df,
        on="restaurant_id",
        how="left",
        suffixes=("", "_rest"),
    )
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