"""Part A data cleaning, audit logging, outlier flagging, and train-only imputation."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

VALID_CITIES = {"Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"}
CITY_MAP = {"Bangalore": "Bengaluru"}
AUDIT_MISSING_COLS = ["distance_km", "prep_time_min", "rider_load", "weather"]
NUMERIC_COLS = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "promo_used",
    "delivery_time_min",
    "cancelled",
    "refund_issued",
]
TS_FORMATS = (
    (r"^\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}$", "%Y-%m-%d %H:%M"),
    (r"^\d{2}/\d{2}/\d{4}\s+\d{2}:\d{2}$", "%d/%m/%Y %H:%M"),
)


def load_raw_orders(path: str = "data/orders.csv") -> pd.DataFrame:
    """Load orders CSV while keeping literal 'NA' strings until cleaning step 2."""
    return pd.read_csv(path, keep_default_na=False, na_values=[""])


def count_missing_cells(df: pd.DataFrame) -> int:
    """Count missing cells across distance_km, prep_time_min, rider_load, and weather."""
    cols = [c for c in AUDIT_MISSING_COLS if c in df.columns]
    return int(df[cols].isna().sum().sum()) if cols else 0


def _format_split_missing(train: pd.DataFrame, test: pd.DataFrame) -> str:
    """Format train and test missing-cell counts for the audit log."""
    return f"train={count_missing_cells(train)}, test={count_missing_cells(test)}"


def _parse_order_value(series: pd.Series) -> pd.Series:
    """Convert order_value_inr values (including strings like 'INR 1,240') to float."""
    cleaned = (
        series.astype(str)
        .str.replace(r"(?i)\binr\b", "", regex=True)
        .str.replace(",", "", regex=False)
        .str.strip()
    )
    return pd.to_numeric(cleaned, errors="raise").astype(float)


def _parse_order_ts(series: pd.Series) -> pd.Series:
    """Parse timestamps using explicit format strings per format without mixed/dayfirst swap."""
    trimmed = series.astype(str).str.strip()
    parsed = pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns]")
    matched_any = pd.Series(False, index=series.index)

    for pattern, fmt in TS_FORMATS:
        mask = trimmed.str.match(pattern)
        if mask.any():
            parsed.loc[mask] = pd.to_datetime(trimmed.loc[mask], format=fmt, errors="raise")
            matched_any |= mask

    if not matched_any.all():
        unmatched_samples = trimmed.loc[~matched_any].unique().tolist()[:5]
        raise ValueError(f"Unrecognised order_ts values: {unmatched_samples}")

    return parsed


def format_audit_markdown_table(rows: list[dict[str, Any]]) -> str:
    """Render cleaning, outlier, and imputation audit steps as a Markdown table."""
    header = (
        "| Step | Row Count | Missing Cells (distance_km, prep_time_min, rider_load, weather) | Notes |\n"
        "| :--- | ---: | ---: | :--- |"
    )
    body = [
        f"| {r['step']} | {r['row_count']} | {r['missing_cells']} | {r.get('notes', '')} |"
        for r in rows
    ]
    return "\n".join([header, *body])


def write_cleaning_audit_report(
    rows: list[dict[str, Any]],
    report_path: str = "reports/partA_data_audit.md",
) -> None:
    """Write or replace the cleaning audit section in reports/partA_data_audit.md."""
    out_path = Path(report_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    section_header = "## Cleaning and Preprocessing Audit Log"
    new_section = f"{section_header}\n\n{format_audit_markdown_table(rows)}\n"

    if not out_path.exists():
        out_path.write_text(
            f"# Part A — Data Foundation and Statistical Audit\n\n{new_section}",
            encoding="utf-8",
        )
        return

    existing = out_path.read_text(encoding="utf-8")
    if section_header not in existing:
        out_path.write_text(f"{existing.rstrip()}\n\n{new_section}", encoding="utf-8")
        return

    before, after_header = existing.split(section_header, 1)
    next_section_pos = after_header.find("\n## ")
    after_section = after_header[next_section_pos:] if next_section_pos != -1 else ""
    merged = (
        f"{before.rstrip()}\n\n{new_section}{after_section}".strip() + "\n"
        if before.strip()
        else f"{new_section}{after_section}".strip() + "\n"
    )
    out_path.write_text(merged, encoding="utf-8")


def _record_step(
    audit_log: list[dict[str, Any]] | None,
    step: str,
    row_count: int | str,
    missing_cells: int | str,
    notes: str,
) -> None:
    """Append an audit step record when an audit log list is supplied."""
    if audit_log is not None:
        audit_log.append(
            {
                "step": step,
                "row_count": row_count,
                "missing_cells": missing_cells,
                "notes": notes,
            }
        )


def clean_orders(
    df: pd.DataFrame,
    audit_log: list[dict[str, Any]] | None = None,
    report_path: str = "reports/partA_data_audit.md",
    write_report: bool = True,
) -> pd.DataFrame:
    """Run cleaning steps 1..4 in sequence, preserving remaining nulls and extreme baskets."""
    _record_step(
        audit_log,
        "Raw input",
        len(df),
        count_missing_cells(df),
        "Loaded with literal 'NA' kept as text until step 2",
    )

    # Step 1: remove exact duplicate rows, keeping first occurrence
    out = df.drop_duplicates(keep="first").copy()
    _record_step(
        audit_log,
        "Cleaning step 1 (deduplicate)",
        len(out),
        count_missing_cells(out),
        "Exact duplicate rows removed (keep='first')",
    )

    # Step 2: standardise strings; replace literal 'NA' in weather with missing value
    out["city"] = out["city"].astype(str).str.strip().str.title().replace(CITY_MAP)
    out["payment_mode"] = out["payment_mode"].astype(str).str.strip().str.lower()
    weather_str = out["weather"].astype(str).str.strip()
    is_missing_weather = out["weather"].isna() | weather_str.isin(
        {"", "NA", "na", "NaN", "nan", "None", "none"}
    )
    out["weather"] = weather_str.where(~is_missing_weather, other=np.nan)
    _record_step(
        audit_log,
        "Cleaning step 2 (standardise strings & NA weather)",
        len(out),
        count_missing_cells(out),
        "City & payment_mode normalised; literal 'NA' in weather converted to missing",
    )

    # Step 3: parse order_value_inr as float and order_ts using explicit format strings
    out["order_value_inr"] = _parse_order_value(out["order_value_inr"])
    out["order_ts"] = _parse_order_ts(out["order_ts"])
    for col in NUMERIC_COLS:
        if col in out.columns and col != "order_value_inr":
            out[col] = pd.to_numeric(out[col], errors="raise")
    _record_step(
        audit_log,
        "Cleaning step 3 (parse types & timestamps)",
        len(out),
        count_missing_cells(out),
        "order_value_inr parsed to float; order_ts parsed by explicit format",
    )

    # Step 4: drop impossible values (items == 0 or non-positive distance_km); keep extreme baskets
    keep_mask = (out["items"] != 0) & (
        out["distance_km"].isna() | (out["distance_km"] > 0)
    )
    out = out.loc[keep_mask].reset_index(drop=True)
    _record_step(
        audit_log,
        "Cleaning step 4 (remove impossible values)",
        len(out),
        count_missing_cells(out),
        "Removed items == 0 and non-positive distance_km; extreme baskets retained",
    )

    if write_report and audit_log is not None:
        write_cleaning_audit_report(audit_log, report_path=report_path)

    return out


def assert_clean_orders(df: pd.DataFrame) -> None:
    """Assert post-cleaning integrity rules and fail loudly if violated."""
    dup_count = int(df.duplicated().sum())
    assert dup_count == 0, f"Expected 0 duplicate rows, found {dup_count}"

    observed_cities = set(df["city"].dropna().unique())
    assert observed_cities == VALID_CITIES, (
        f"Expected cities {VALID_CITIES}, found {observed_cities}"
    )

    invalid_items = int((df["items"] < 1).sum())
    assert invalid_items == 0, f"Found {invalid_items} rows with items < 1"

    present_dist = df["distance_km"].dropna()
    invalid_dist = int((present_dist <= 0).sum())
    assert invalid_dist == 0, f"Found {invalid_dist} rows with non-positive distance_km"

    assert pd.api.types.is_datetime64_any_dtype(df["order_ts"]), (
        f"Expected datetime order_ts, got {df['order_ts'].dtype}"
    )
    unparsed_ts = int(df["order_ts"].isna().sum())
    assert unparsed_ts == 0, f"Found {unparsed_ts} unparsed order_ts rows"

    window_start = pd.Timestamp("2026-01-01 00:00:00")
    window_end = pd.Timestamp("2026-04-30 23:59:59")
    out_of_window = int(
        ((df["order_ts"] < window_start) | (df["order_ts"] > window_end)).sum()
    )
    assert out_of_window == 0, (
        f"Found {out_of_window} order_ts rows outside [2026-01-01 00:00, 2026-04-30 23:59]"
    )

    assert pd.api.types.is_numeric_dtype(df["order_value_inr"]), (
        f"Expected numeric order_value_inr, got {df['order_value_inr'].dtype}"
    )


def split_orders_stratified(
    df: pd.DataFrame,
    test_size: float = 0.20,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split cleaned orders 80/20 stratified on `cancelled` with seed 42."""
    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=df["cancelled"],
    )
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)


def _apply_outlier_flag(
    df: pd.DataFrame, lower: float, upper: float
) -> pd.DataFrame:
    """Return a copy with `is_value_outlier` set to 1 outside [lower, upper]."""
    out = df.copy()
    out["is_value_outlier"] = (
        (out["order_value_inr"] < lower) | (out["order_value_inr"] > upper)
    ).astype(int)
    return out


def flag_outliers(
    train: pd.DataFrame,
    test: pd.DataFrame,
    audit_log: list[dict[str, Any]] | None = None,
    report_path: str = "reports/partA_data_audit.md",
    write_report: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Compute IQR fences on train only, add `is_value_outlier`, and keep all rows."""
    q1 = float(train["order_value_inr"].quantile(0.25))
    q3 = float(train["order_value_inr"].quantile(0.75))
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    train_flagged = _apply_outlier_flag(train, lower, upper)
    test_flagged = _apply_outlier_flag(test, lower, upper)

    summary = {
        "q1": q1,
        "q3": q3,
        "iqr": iqr,
        "lower_fence": lower,
        "upper_fence": upper,
        "train_outliers": int(train_flagged["is_value_outlier"].sum()),
        "test_outliers": int(test_flagged["is_value_outlier"].sum()),
    }

    _record_step(
        audit_log,
        "Outlier flag (train IQR fences)",
        f"train={len(train_flagged)}, test={len(test_flagged)}",
        _format_split_missing(train_flagged, test_flagged),
        (
            f"Flagged is_value_outlier=1: train={summary['train_outliers']}, "
            f"test={summary['test_outliers']} (rows retained)"
        ),
    )
    if write_report and audit_log is not None:
        write_cleaning_audit_report(audit_log, report_path=report_path)

    return train_flagged, test_flagged, summary


def impute_train_test(
    train: pd.DataFrame,
    test: pd.DataFrame,
    audit_log: list[dict[str, Any]] | None = None,
    report_path: str = "reports/partA_data_audit.md",
    write_report: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit numeric medians & weather mode on train only, apply to both, and assert 0 nulls."""
    train_imp = train.copy()
    test_imp = test.copy()

    for col in NUMERIC_COLS:
        if col in train_imp.columns:
            median_val = float(train_imp[col].median())
            train_imp[col] = train_imp[col].fillna(median_val)
            if col in test_imp.columns:
                test_imp[col] = test_imp[col].fillna(median_val)

    if "weather" in train_imp.columns:
        weather_mode = train_imp["weather"].mode(dropna=True).iloc[0]
        train_imp["weather"] = train_imp["weather"].fillna(weather_mode)
        if "weather" in test_imp.columns:
            test_imp["weather"] = test_imp["weather"].fillna(weather_mode)

    assert int(train_imp.isna().sum().sum()) == 0, "Missing values remain in train_imp"
    assert int(test_imp.isna().sum().sum()) == 0, "Missing values remain in test_imp"

    _record_step(
        audit_log,
        "Imputation (train medians & weather mode)",
        f"train={len(train_imp)}, test={len(test_imp)}",
        _format_split_missing(train_imp, test_imp),
        "Fitted on train only; zero missing values in both sets",
    )
    if write_report and audit_log is not None:
        write_cleaning_audit_report(audit_log, report_path=report_path)

    return train_imp, test_imp