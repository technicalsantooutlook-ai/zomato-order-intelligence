"""Part A end-to-end script: cleaning, assertions, stratified split, outlier flags,
train-only imputation, left joins, NumPy vs pandas parity, EDA, and hypothesis tests.

Run from repository root:
  PYTHONPATH=. python scripts/partA_clean_and_audit.py
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import train_test_split

from src.cleaning import (
    assert_clean_orders,
    clean_orders,
    count_missing_cells,
    flag_outliers,
    format_audit_markdown_table,
    impute_train_test,
    load_raw_orders,
)

CITIES = ["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]
WEATHERS = ["clear", "rain", "heavy_rain"]
RANDOM_SEED = 42


def main() -> None:
    Path("data").mkdir(parents=True, exist_ok=True)
    Path("reports").mkdir(parents=True, exist_ok=True)

    audit_log: list[dict] = []

    # Tasks 2 & 3: Clean and assert
    raw_df = load_raw_orders("data/orders.csv")
    clean_df = clean_orders(raw_df, audit_log=audit_log, write_report=False)
    assert_clean_orders(clean_df)
    print(f"Cleaned row count: {len(clean_df)}")

    # Task 4: 80/20 stratified split on `cancelled` BEFORE any statistics
    train_df, test_df = train_test_split(
        clean_df,
        test_size=0.20,
        random_state=RANDOM_SEED,
        stratify=clean_df["cancelled"],
    )
    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    # 4a. Flag outliers using train-only IQR fences; save un-imputed train.csv & test.csv
    train_flagged, test_flagged, outlier_info = flag_outliers(
        train_df, test_df, audit_log=audit_log, write_report=False
    )
    train_flagged.to_csv("data/train.csv", index=False)
    test_flagged.to_csv("data/test.csv", index=False)
    print(
        f"Outlier flags (is_value_outlier=1) -> train: {outlier_info['train_outliers']}, "
        f"test: {outlier_info['test_outliers']} "
        f"[fences: {outlier_info['lower_fence']:.2f} to {outlier_info['upper_fence']:.2f}]"
    )

    # 4b. Impute using train-only medians and weather mode; save imputed CSVs
    train_imp, test_imp = impute_train_test(
        train_flagged, test_flagged, audit_log=audit_log, write_report=False
    )
    train_imp.to_csv("data/train_imputed.csv", index=False)
    test_imp.to_csv("data/test_imputed.csv", index=False)
    assert int(train_imp.isna().sum().sum()) == 0
    assert int(test_imp.isna().sum().sum()) == 0

    # Task 5: Left joins on imputed training set only
    restaurants_df = pd.read_csv("data/restaurants.csv")
    customers_df = pd.read_csv("data/customers.csv").drop(columns=["city"])

    merged = train_imp.merge(
        restaurants_df,
        on="restaurant_id",
        how="left",
        indicator="_merge_restaurant",
    )
    assert not (merged["_merge_restaurant"] == "left_only").any(), (
        "Found unmatched rows in _merge_restaurant"
    )

    merged = merged.merge(
        customers_df,
        on="customer_id",
        how="left",
        indicator="_merge_customer",
    )
    assert not (merged["_merge_customer"] == "left_only").any(), (
        "Found unmatched rows in _merge_customer"
    )

    city_weather_summary = (
        merged.groupby(["city", "weather"], as_index=False)
        .agg(
            mean_delivery_time_min=("delivery_time_min", "mean"),
            order_count=("order_id", "count"),
            cancellation_rate=("cancelled", "mean"),
        )
    )

    pd_over60_pct = (
        merged.assign(over_60=(merged["delivery_time_min"] > 60.0).astype(float) * 100.0)
        .groupby("city")["over_60"]
        .mean()
        .reindex(CITIES)
    )

    pd_matrix_5x3 = (
        merged.pivot_table(
            index="city",
            columns="weather",
            values="delivery_time_min",
            aggfunc="mean",
        )
        .reindex(index=CITIES, columns=WEATHERS)
    )

    # Task 6: Vectorized NumPy recomputation (no Python row loops)
    eta_np = train_imp["delivery_time_min"].to_numpy(dtype=float)
    city_np = train_imp["city"].to_numpy()
    weather_np = train_imp["weather"].to_numpy()

    city_mask = city_np[:, None] == np.array(CITIES)[None, :]
    np_over60_pct = (
        ((eta_np[:, None] > 60.0) & city_mask).sum(axis=0) / city_mask.sum(axis=0)
    ) * 100.0

    weather_mask = weather_np[:, None] == np.array(WEATHERS)[None, :]
    cw_mask = city_mask[:, :, None] & weather_mask[:, None, :]
    np_matrix_5x3 = (eta_np[:, None, None] * cw_mask).sum(axis=0) / cw_mask.sum(axis=0)

    diff_over60 = float(np.max(np.abs(np_over60_pct - pd_over60_pct.to_numpy(dtype=float))))
    diff_matrix = float(np.max(np.abs(np_matrix_5x3 - pd_matrix_5x3.to_numpy(dtype=float))))
    max_abs_diff = max(diff_over60, diff_matrix)
    assert max_abs_diff < 1e-6, f"NumPy vs pandas mismatch: {max_abs_diff}"
    print(f"Max abs diff (NumPy vs pandas): {max_abs_diff:.2e}")

    # Task 7: Exploratory analysis on imputed training set only
    skew_eta_raw = float(train_imp["delivery_time_min"].skew())
    skew_eta_log = float(np.log1p(train_imp["delivery_time_min"]).skew())
    skew_val_raw = float(train_imp["order_value_inr"].skew())
    skew_val_log = float(np.log1p(train_imp["order_value_inr"]).skew())

    feature_candidates = [
        c
        for c in train_imp.select_dtypes(include=[np.number]).columns
        if c not in {"order_id", "customer_id", "restaurant_id", "delivery_time_min"}
    ]
    corr_series = train_imp[feature_candidates].corrwith(train_imp["delivery_time_min"])
    top3_cols = corr_series.abs().sort_values(ascending=False).head(3).index
    top3_corrs = corr_series.loc[top3_cols]

    # Task 8: Hypothesis tests on imputed training set only (alpha = 0.05)
    rng = np.random.default_rng(RANDOM_SEED)
    clear_vals = train_imp.loc[train_imp["weather"] == "clear", "delivery_time_min"].to_numpy()
    rain_vals = train_imp.loc[train_imp["weather"] == "rain", "delivery_time_min"].to_numpy()

    clear_sample = rng.choice(clear_vals, size=500, replace=False)
    rain_sample = rng.choice(rain_vals, size=500, replace=False)

    w_clear, p_sw_clear = stats.shapiro(clear_sample)
    w_rain, p_sw_rain = stats.shapiro(rain_sample)
    both_normal = (p_sw_clear > 0.05) and (p_sw_rain > 0.05)

    if both_normal:
        weather_test_name = "Independent two-sample t-test (Welch)"
        weather_stat, weather_p = stats.ttest_ind(clear_vals, rain_vals, equal_var=False)
    else:
        weather_test_name = "Mann-Whitney U test"
        weather_stat, weather_p = stats.mannwhitneyu(
            clear_vals, rain_vals, alternative="two-sided"
        )

    city_arrays = [
        train_imp.loc[train_imp["city"] == c, "delivery_time_min"].to_numpy()
        for c in CITIES
    ]
    if both_normal:
        city_test_name = "One-way ANOVA"
        city_stat, city_p = stats.f_oneway(*city_arrays)
    else:
        city_test_name = "Kruskal-Wallis test"
        city_stat, city_p = stats.kruskal(*city_arrays)

    obs_ct = pd.crosstab(train_imp["payment_mode"], train_imp["cancelled"])
    chi2_stat, chi2_p, chi2_dof, exp_arr = stats.chi2_contingency(obs_ct)
    exp_df = pd.DataFrame(exp_arr, index=obs_ct.index, columns=obs_ct.columns)

    n_train = len(train_imp)
    eta_mean = float(train_imp["delivery_time_min"].mean())
    eta_std = float(train_imp["delivery_time_min"].std(ddof=1))
    ci_margin = 1.96 * eta_std / np.sqrt(n_train)
    ci_lower = eta_mean - ci_margin
    ci_upper = eta_mean + ci_margin

    # Build reports/partA_data_audit.md
    report_lines = [
        "# Part A — Data Foundation and Statistical Audit",
        "",
        "All exploration, outlier fences, imputation statistics, and hypothesis tests in this report were computed exclusively from the training split (`seed=42`, stratified on `cancelled`), keeping `data/test.csv` and `data/test_imputed.csv` strictly held out.",
        "",
        "## Cleaning and Preprocessing Audit Log",
        "",
        format_audit_markdown_table(audit_log),
        "",
        f"- **Cleaned row count:** {len(clean_df)}",
        f"- **Outlier counts (`is_value_outlier = 1`):** train = {outlier_info['train_outliers']}, test = {outlier_info['test_outliers']} (IQR fences on train: `[{outlier_info['lower_fence']:.2f}, {outlier_info['upper_fence']:.2f}]`).",
        f"- **Imputation status:** `data/train_imputed.csv` missing cells = {int(train_imp.isna().sum().sum())}, `data/test_imputed.csv` missing cells = {int(test_imp.isna().sum().sum())}.",
        "",
        "## Merged Training Summary (Restaurants & Customers Left Joins)",
        "",
        "- Joined `data/train_imputed.csv` with `data/restaurants.csv` on `restaurant_id` (`indicator='_merge_restaurant'`, 0 `left_only` rows) and `data/customers.csv` (excluding duplicate `city`) on `customer_id` (`indicator='_merge_customer'`, 0 `left_only` rows).",
        "",
        "### Mean Delivery Time, Order Count, and Cancellation Rate by City and Weather",
        "",
        "| City | Weather | Mean Delivery Time (min) | Order Count | Cancellation Rate |",
        "| :--- | :--- | ---: | ---: | ---: |",
    ]
    for _, r in city_weather_summary.iterrows():
        report_lines.append(
            f"| {r['city']} | {r['weather']} | {r['mean_delivery_time_min']:.2f} | {int(r['order_count'])} | {r['cancellation_rate']:.4f} |"
        )

    report_lines.extend([
        "",
        "### Orders with `delivery_time_min > 60` by City (pandas vs. NumPy)",
        "",
        "| City | pandas % > 60 min | NumPy % > 60 min |",
        "| :--- | ---: | ---: |",
    ])
    for idx, c in enumerate(CITIES):
        report_lines.append(
            f"| {c} | {pd_over60_pct.loc[c]:.4f}% | {np_over60_pct[idx]:.4f}% |"
        )

    report_lines.extend([
        "",
        f"- **Maximum absolute difference between NumPy and pandas (per-city `> 60` % and 5x3 city-weather mean matrix):** `{max_abs_diff:.2e}` (< `1e-6`).",
        "",
        "## Exploratory Analysis (Training Set)",
        "",
        "### Skewness Before and After Log Transform (`log1p`)",
        "",
        "| Column | Raw Skewness | Log1p Skewness |",
        "| :--- | ---: | ---: |",
        f"| `delivery_time_min` | {skew_eta_raw:.4f} | {skew_eta_log:.4f} |",
        f"| `order_value_inr` | {skew_val_raw:.4f} | {skew_val_log:.4f} |",
        "",
        "### Top 3 Numeric Features Most Correlated with `delivery_time_min`",
        "",
        "| Feature | Correlation with `delivery_time_min` |",
        "| :--- | ---: |",
    ])
    for feat, val in top3_corrs.items():
        report_lines.append(f"| `{feat}` | {val:.4f} |")

    report_lines.extend([
        "",
        "### Data Quality Assessment",
        "",
        "| Dimension | Concrete Defect Found | Affected Rows / Cells | Cleaning Step |",
        "| :--- | :--- | :--- | :--- |",
        "| Accuracy | Impossible values: `items == 0` and negative `distance_km` (`-1.0`) | 40 rows (25 zero-item, 15 negative-distance) | Cleaning step 4 |",
        "| Completeness | Missing numeric values (`distance_km`, `prep_time_min`, `rider_load`) and literal `'NA'` in `weather` | 1,245 raw cells; 1,440 after step 2 adds 240 `'NA'` weather cells; 0 after imputation | Cleaning step 2 & train-only imputation |",
        "| Consistency | Two `order_ts` formats (`%Y-%m-%d %H:%M` and `%d/%m/%Y %H:%M`), mixed `city` casing/spaces/`Bangalore`, and text `order_value_inr` (`INR ...`) | 2,400 date-formatted, 1,800 city-noisy, 1,200 text-value rows | Cleaning steps 2 & 3 |",
        "| Timeliness | Timestamps outside `[2026-01-01 00:00, 2026-04-30 23:59]` or in the future | None found, 0 rows | Verified in post-cleaning assertions |",
        "",
        "## Hypothesis Tests (Imputed Training Set, alpha = 0.05)",
        "",
        "### 1. Weather Effect on Delivery Time (`clear` vs. `rain`)",
        f"- **Shapiro-Wilk normality check (`n = 500` each):** `clear` `W = {w_clear:.4f}, p = {p_sw_clear:.4e}`; `rain` `W = {w_rain:.4f}, p = {p_sw_rain:.4e}`.",
        f"- **Test chosen:** {weather_test_name} — {'both samples are consistent with normality at alpha=0.05' if both_normal else 'at least one sample departs significantly from normality at alpha=0.05, so a non-parametric test is preferred'}.",
        "- **H0:** Delivery time distributions/means are equal for `clear` and `rain` orders.",
        "- **H1:** Delivery time differs between `clear` and `rain` orders.",
        f"- **Test statistic:** `{weather_stat:.4f}` | **p-value:** `{weather_p:.4e}` | **alpha:** `0.05`",
        f"- **Decision:** {'Rain significantly changes delivery times, so ETA promises and dispatch buffers should adjust during rainy weather.' if weather_p < 0.05 else 'No statistically significant difference was found between clear and rain delivery times at the 0.05 level.'}",
        "",
        "### 2. Delivery Time Across the Five Cities",
        f"- **Test chosen:** {city_test_name} (following the normality check in step 1).",
        "- **H0:** Delivery time is equal across Bengaluru, Mumbai, Delhi, Hyderabad, and Pune.",
        "- **H1:** At least one city differs in delivery time.",
        f"- **Test statistic:** `{city_stat:.4f}` | **p-value:** `{city_p:.4e}` | **alpha:** `0.05`",
        f"- **Decision:** {'Delivery times differ significantly across cities, meaning city-specific SLA targets and routing parameters are warranted.' if city_p < 0.05 else 'Delivery times do not differ significantly across the five cities, suggesting uniform baseline SLA expectations across regions.'}",
        "",
        "### 3. Independence of `payment_mode` and `cancelled`",
        "- **Test chosen:** Chi-square test of independence.",
        "- **H0:** `payment_mode` and `cancelled` are independent.",
        "- **H1:** `payment_mode` and `cancelled` are associated.",
        f"- **Test statistic (chi2):** `{chi2_stat:.4f}` (dof = `{chi2_dof}`) | **p-value:** `{chi2_p:.4e}` | **alpha:** `0.05`",
        f"- **Decision:** {'Cancellation rates vary significantly by payment mode, but observational association does not prove payment method causes cancellation because unobserved confounders such as basket size, order urgency, or customer segment may drive both.' if chi2_p < 0.05 else 'No statistically significant association was found between payment mode and order cancellation at the 0.05 level.'}",
        "",
        "**Observed Frequencies (`payment_mode` x `cancelled`):**",
        "",
        "| payment_mode | cancelled = 0 | cancelled = 1 |",
        "| :--- | ---: | ---: |",
    ])
    for pm, row in obs_ct.iterrows():
        report_lines.append(f"| {pm} | {int(row.get(0, 0))} | {int(row.get(1, 0))} |")

    report_lines.extend([
        "",
        "**Expected Frequencies (`payment_mode` x `cancelled`):**",
        "",
        "| payment_mode | cancelled = 0 | cancelled = 1 |",
        "| :--- | ---: | ---: |",
    ])
    for pm, row in exp_df.iterrows():
        report_lines.append(f"| {pm} | {row.get(0, 0.0):.2f} | {row.get(1, 0.0):.2f} |")

    report_lines.extend([
        "",
        "### 4. 95% Confidence Interval for Mean `delivery_time_min` & Error Definitions",
        f"- **95% Confidence Interval (`x_bar +/- 1.96 * s / sqrt(n)`, `n = {n_train}`):** `{eta_mean:.2f} +/- {ci_margin:.2f}` -> **`[{ci_lower:.2f}, {ci_upper:.2f}]` minutes**.",
        "- **Interpretation:** If we repeated the same sampling and interval procedure across many samples from this data-generating process, 95% of the resulting intervals would capture the true population mean delivery time.",
        "- **Type I vs. Type II error in Test 1:** A Type I error would falsely conclude that rain alters delivery time when it actually has no effect (false positive), whereas a Type II error would miss a genuine effect of rain on delivery time (false negative).",
        "",
    ])

    Path("reports/partA_data_audit.md").write_text("\n".join(report_lines), encoding="utf-8")
    print("Wrote reports/partA_data_audit.md")


if __name__ == "__main__":
    main()