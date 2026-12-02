"""Part A data cleaning, audit logging, outlier flagging, and train-only imputation."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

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


def load_raw_orders(path: str = "data/orders.csv") -> pd.DataFrame:
    """Load orders CSV keeping literal 'NA' strings until cleaning step 2."""
    return pd.read_csv(path, keep_default_na=False, na_values=[""])


def count_missing_cells(df: pd.DataFrame) -> int:
    """Count total missing cells across distance_km, prep_time_min, rider_load, and weather."""
    cols = [c for c in AUDIT_MISSING_COLS if c in df.columns]
    return int(df[cols].isna().sum().sum())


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
    """Parse timestamps with explicit format strings for %Y-%m-%d %H:%M and %d/%m/%Y %H:%M."""
    s = series.astype(str).str.strip()
    ymd_mask = s.str.match(r"^\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}$")
    dmy_mask = s.str.match(r"^\d{2}/\d{2}/\d{4}\s+\d{2}:\d{2}$")

    parsed = pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns]")
    if ymd_mask.any():
        parsed.loc[ymd_mask] = pd.to_datetime(
            s.loc[ymd_mask], format="%Y-%m-%d %H:%M", errors="raise"
        )
    if dmy_mask.any():
        parsed.loc[dmy_mask] = pd.to_datetime(
            s.loc[dmy_mask], format="%d/%m/%Y %H:%M", errors="raise"
        )

    unmatched = ~(ymd_mask | dmy_mask)
    if unmatched.any():
        samples = s.loc[unmatched].unique().tolist()[:5]
        raise ValueError(f"Unrecognised order_ts values: {samples}")
    return parsed


def format_audit_markdown_table(rows: list[dict]) -> str:
    """Render cleaning, outlier, and imputation step metrics as a Markdown table."""
    lines = [
        "| Step | Row Count | Missing Cells (distance_km, prep_time_min, rider_load, weather) | Notes |",
        "| :--- | ---: | ---: | :--- |",
    ]
    for r in rows:
        lines.append(
            f"| {r['step']} | {r['row_count']} | {r['missing_cells']} | {r.get('notes', '')} |"
        )
    return "\n".join(lines)


def write_cleaning_audit_report(
    rows: list[dict], report_path: str = "reports/partA_data_audit.md"
) -> None:
    """Write or update the cleaning audit Markdown table in reports/partA_data_audit.md."""
    out_path = Path(report_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    section_header = "## Cleaning and Preprocessing Audit Log"
    table_md = format_audit_markdown_table(rows)
    new_block = f"{section_header}\n\n{table_md}\n"

    if out_path.exists():
        existing = out_path.read_text(encoding="utf-8")
        if section_header in existing:
            prefix = existing.split(section_header, 1)[0].rstrip()
            remainder = existing.split(section_header, 1)[1]
            next_heading_idx = remainder.find("\n## ")
            suffix = remainder[next_heading_idx:] if next_heading_idx != -1 else ""
            updated = (
                f"{prefix}\n\n{new_block}{suffix}"
                if prefix
                else f"{new_block}{suffix}"
            )
            out_path.write_text(updated.strip() + "\n", encoding="utf-8")
            return

    out_path.write_text(
        f"# Part A — Data Foundation and Statistical Audit\n\n{new_block}",
        encoding="utf-8",
    )


def clean_orders(
    df: pd.DataFrame,
    audit_log: list[dict] | None = None,
    report_path: str = "reports/partA_data_audit.md",
    write_report: bool = True,
) -> pd.DataFrame:
    """Clean raw orders through steps 1..4 in order and log row & missing counts."""
    steps = audit_log if audit_log is not None else []
    steps.append(
        {
            "step": "Raw input",
            "row_count": len(df),
            "missing_cells": count_missing_cells(df),
            "notes": "Loaded with literal 'NA' preserved until step 2",
        }
    )

    # Step 1: remove exact duplicate rows, keeping the first occurrence
    out = df.drop_duplicates(keep="first").copy()
    steps.append(
        {
            "step": "Cleaning step 1 (deduplicate)",
            "row_count": len(out),
            "missing_cells": count_missing_cells(out),
            "notes": "Exact duplicate rows removed (keep='first')",
        }
    )

    # Step 2: standardise strings and convert literal 'NA' in weather to true missing value
    out["city"] = out["city"].astype(str).str.strip().str.title().replace(CITY_MAP)
    out["payment_mode"] = out["payment_mode"].astype(str).str.strip().str.lower()
    weather_clean = out["weather"].astype(str).str.strip()
    out["weather"] = weather_clean.where(
        ~weather_clean.isin(["", "NA", "na", "NaN", "nan"]), other=np.nan
    )
    steps.append(
        {
            "step": "Cleaning step 2 (standardise strings & NA weather)",
            "row_count": len(out),
            "missing_cells": count_missing_cells(out),
            "notes": "City normalised; literal 'NA' in weather converted to missing",
        }
    )

    # Step 3: correct types (float order_value_inr and explicit-format order_ts)
    out["order_value_inr"] = _parse_order_value(out["order_value_inr"])
    out["order_ts"] = _parse_order_ts(out["order_ts"])
    for col in NUMERIC_COLS:
        if col in out.columns and col != "order_value_inr":
            out[col] = pd.to_numeric(out[col], errors="raise")
    steps.append(
        {
            "step": "Cleaning step 3 (parse types & timestamps)",
            "row_count": len(out),
            "missing_cells": count_missing_cells(out),
            "notes": "order_value_inr -> float; order_ts parsed by explicit format",
        }
    )

    # Step 4: remove impossible values (items == 0 or negative distance_km)
    valid_items = out["items"] != 0
    valid_dist = out["distance_km"].isna() | (out["distance_km"] >= 0)
    out = out.loc[valid_items & valid_dist].reset_index(drop=True)
    steps.append(
        {
            "step": "Cleaning step 4 (remove impossible values)",
            "row_count": len(out),
            "missing_cells": count_missing_cells(out),
            "notes": "Dropped items == 0 and distance_km < 0; extreme baskets kept",
        }
    )

    if write_report:
        write_cleaning_audit_report(steps, report_path=report_path)

    return out


def assert_clean_orders(df: pd.DataFrame) -> None:
    """Run post-cleaning assertions and raise AssertionError if any fail."""
    assert int(df.duplicated().sum()) == 0, "Exact duplicate rows remain"
    assert set(df["city"].dropna().unique()) == VALID_CITIES, (
        f"Unexpected city values: {set(df['city'].dropna().unique())}"
    )
    assert (df["items"] >= 1).all(), "Rows with items < 1 remain"
    non_null_dist = df["distance_km"].dropna()
    assert (non_null_dist > 0).all(), "Rows with non-positive distance_km remain"
    assert pd.api.types.is_datetime64_any_dtype(df["order_ts"]), "order_ts is not datetime"
    assert df["order_ts"].notna().all(), "Unparsed order_ts entries remain"
    min_ts = pd.Timestamp("2026-01-01 00:00:00")
    max_ts = pd.Timestamp("2026-04-30 23:59:59")
    assert ((df["order_ts"] >= min_ts) & (df["order_ts"] <= max_ts)).all(), (
        "order_ts outside [2026-01-01 00:00, 2026-04-30 23:59]"
    )
    assert pd.api.types.is_numeric_dtype(df["order_value_inr"]), (
        "order_value_inr is not numeric"
    )


def flag_outliers(
    train: pd.DataFrame,
    test: pd.DataFrame,
    audit_log: list[dict] | None = None,
    report_path: str = "reports/partA_data_audit.md",
    write_report: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Flag order_value_inr outside train IQR fences without dropping or capping rows."""
    q1 = float(train["order_value_inr"].quantile(0.25))
    q3 = float(train["order_value_inr"].quantile(0.75))
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    train_flagged = train.copy()
    test_flagged = test.copy()
    train_flagged["is_value_outlier"] = (
        (train_flagged["order_value_inr"] < lower)
        | (train_flagged["order_value_inr"] > upper)
    ).astype(int)
    test_flagged["is_value_outlier"] = (
        (test_flagged["order_value_inr"] < lower)
        | (test_flagged["order_value_inr"] > upper)
    ).astype(int)

    info = {
        "q1": q1,
        "q3": q3,
        "iqr": iqr,
        "lower_fence": lower,
        "upper_fence": upper,
        "train_outliers": int(train_flagged["is_value_outlier"].sum()),
        "test_outliers": int(test_flagged["is_value_outlier"].sum()),
    }

    if audit_log is not None:
        audit_log.append(
            {
                "step": "Outlier flag (train IQR fences)",
                "row_count": f"train={len(train_flagged)}, test={len(test_flagged)}",
                "missing_cells": (
                    f"train={count_missing_cells(train_flagged)}, "
                    f"test={count_missing_cells(test_flagged)}"
                ),
                "notes": (
                    f"Flagged is_value_outlier=1: train={info['train_outliers']}, "
                    f"test={info['test_outliers']} (rows kept intact)"
                ),
            }
        )
        if write_report:
            write_cleaning_audit_report(audit_log, report_path=report_path)

    return train_flagged, test_flagged, info


def impute_train_test(
    train: pd.DataFrame,
    test: pd.DataFrame,
    audit_log: list[dict] | None = None,
    report_path: str = "reports/partA_data_audit.md",
    write_report: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit numeric medians and weather mode on train only, transform both, and assert 0 nulls."""
    train_imp = train.copy()
    test_imp = test.copy()

    for col in NUMERIC_COLS:
        if col in train_imp.columns:
            median_val = float(train_imp[col].median())
            train_imp[col] = train_imp[col].fillna(median_val)
            test_imp[col] = test_imp[col].fillna(median_val)

    if "weather" in train_imp.columns:
        weather_mode = train_imp["weather"].mode(dropna=True).iloc[0]
        train_imp["weather"] = train_imp["weather"].fillna(weather_mode)
        test_imp["weather"] = test_imp["weather"].fillna(weather_mode)

    assert int(train_imp.isna().sum().sum()) == 0, "Missing values remain in train_imp"
    assert int(test_imp.isna().sum().sum()) == 0, "Missing values remain in test_imp"

    if audit_log is not None:
        audit_log.append(
            {
                "step": "Imputation (train medians & weather mode)",
                "row_count": f"train={len(train_imp)}, test={len(test_imp)}",
                "missing_cells": (
                    f"train={count_missing_cells(train_imp)}, "
                    f"test={count_missing_cells(test_imp)}"
                ),
                "notes": "Zero missing values in imputed train/test sets",
            }
        )
        if write_report:
            write_cleaning_audit_report(audit_log, report_path=report_path)

    return train_imp, test_imp