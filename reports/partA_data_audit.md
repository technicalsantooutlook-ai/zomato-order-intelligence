# Part A — Data Foundation and Statistical Audit

All exploration, outlier fences, imputation statistics, and hypothesis tests in this report were computed exclusively from the training split (`seed=42`, stratified on `cancelled`), keeping `data/test.csv` and `data/test_imputed.csv` strictly held out.

## Cleaning and Preprocessing Audit Log

| Step | Row Count | Missing Cells (distance_km, prep_time_min, rider_load, weather) | Notes |
| :--- | ---: | ---: | :--- |
| Raw input | 12400 | 1245 | Loaded with literal 'NA' kept as text until step 2 |
| Cleaning step 1 (deduplicate) | 12000 | 1200 | Exact duplicate rows removed (keep='first') |
| Cleaning step 2 (standardise strings & NA weather) | 12000 | 1440 | City & payment_mode normalised; literal 'NA' in weather converted to missing |
| Cleaning step 3 (parse types & timestamps) | 12000 | 1440 | order_value_inr parsed to float; order_ts parsed by explicit format |
| Cleaning step 4 (remove impossible values) | 11960 | 1437 | Removed items == 0 and non-positive distance_km; extreme baskets retained |
| Outlier flag (train IQR fences) | train=9568, test=2392 | train=1148, test=289 | Flagged is_value_outlier=1: train=124, test=30 (rows retained) |
| Imputation (train medians & weather mode) | train=9568, test=2392 | train=0, test=0 | Fitted on train only; zero missing values in both sets |

- **Cleaned row count:** 11960
- **Outlier counts (`is_value_outlier = 1`):** train = 124, test = 30 (IQR fences on train: `[-589.00, 2059.00]`).
- **Imputation status:** `data/train_imputed.csv` missing cells = 0, `data/test_imputed.csv` missing cells = 0.

## Merged Training Summary (Restaurants & Customers Left Joins)

- Joined `data/train_imputed.csv` with `data/restaurants.csv` on `restaurant_id` (`indicator='_merge_restaurant'`, 0 `left_only` rows) and `data/customers.csv` (excluding duplicate `city`) on `customer_id` (`indicator='_merge_customer'`, 0 `left_only` rows).

### Mean Delivery Time, Order Count, and Cancellation Rate by City and Weather

| City | Weather | Mean Delivery Time (min) | Order Count | Cancellation Rate |
| :--- | :--- | ---: | ---: | ---: |
| Bengaluru | clear | 51.68 | 1332 | 0.0593 |
| Bengaluru | heavy_rain | 65.62 | 140 | 0.1643 |
| Bengaluru | rain | 57.99 | 420 | 0.0524 |
| Delhi | clear | 51.39 | 1304 | 0.0521 |
| Delhi | heavy_rain | 64.71 | 149 | 0.1342 |
| Delhi | rain | 57.21 | 409 | 0.0465 |
| Hyderabad | clear | 51.42 | 1249 | 0.0568 |
| Hyderabad | heavy_rain | 65.84 | 119 | 0.1176 |
| Hyderabad | rain | 56.65 | 365 | 0.0630 |
| Mumbai | clear | 51.50 | 1502 | 0.0732 |
| Mumbai | heavy_rain | 64.61 | 186 | 0.1344 |
| Mumbai | rain | 58.15 | 431 | 0.0742 |
| Pune | clear | 51.62 | 1372 | 0.0510 |
| Pune | heavy_rain | 67.69 | 162 | 0.1605 |
| Pune | rain | 57.22 | 428 | 0.0561 |

### Orders with `delivery_time_min > 60` by City (pandas vs. NumPy)

| City | pandas % > 60 min | NumPy % > 60 min |
| :--- | ---: | ---: |
| Bengaluru | 30.2854% | 30.2854% |
| Mumbai | 30.1085% | 30.1085% |
| Delhi | 30.7197% | 30.7197% |
| Hyderabad | 29.1979% | 29.1979% |
| Pune | 30.0204% | 30.0204% |

- **Maximum absolute difference between NumPy and pandas (per-city `> 60` % and 5x3 city-weather mean matrix):** `1.07e-13` (< `1e-6`).

## Exploratory Analysis (Training Set)

### Skewness Before and After Log Transform (`log1p`)

| Column | Raw Skewness | Log1p Skewness |
| :--- | ---: | ---: |
| `delivery_time_min` | 0.7173 | -0.0730 |
| `order_value_inr` | 10.5778 | 0.6741 |

### Top 3 Numeric Features Most Correlated with `delivery_time_min`

| Feature | Correlation with `delivery_time_min` |
| :--- | ---: |
| `distance_km` | 0.7820 |
| `prep_time_min` | 0.3703 |
| `rider_load` | 0.1915 |

### Data Quality Assessment

| Dimension | Concrete Defect Found | Affected Rows / Cells | Cleaning Step |
| :--- | :--- | :--- | :--- |
| Accuracy | Impossible values: `items == 0` and negative `distance_km` (`-1.0`) | 40 rows (25 zero-item, 15 negative-distance) | Cleaning step 4 |
| Completeness | Missing numeric values (`distance_km`, `prep_time_min`, `rider_load`) and literal `'NA'` in `weather` | 1,245 raw cells; 1,440 after step 2 adds 240 `'NA'` weather cells; 0 after imputation | Cleaning step 2 & train-only imputation |
| Consistency | Two `order_ts` formats (`%Y-%m-%d %H:%M` and `%d/%m/%Y %H:%M`), mixed `city` casing/spaces/`Bangalore`, and text `order_value_inr` (`INR ...`) | 2,400 date-formatted, 1,800 city-noisy, 1,200 text-value rows | Cleaning steps 2 & 3 |
| Timeliness | Timestamps outside `[2026-01-01 00:00, 2026-04-30 23:59]` or in the future | None found, 0 rows | Verified in post-cleaning assertions |

## Hypothesis Tests (Imputed Training Set, alpha = 0.05)

### 1. Weather Effect on Delivery Time (`clear` vs. `rain`)
- **Shapiro-Wilk normality check (`n = 500` each):** `clear` `W = 0.9619, p = 4.3140e-10`; `rain` `W = 0.9763, p = 3.0709e-07`.
- **Test chosen:** Mann-Whitney U test — at least one sample departs significantly from normality at alpha=0.05, so a non-parametric test is preferred.
- **H0:** Delivery time distributions/means are equal for `clear` and `rain` orders.
- **H1:** Delivery time differs between `clear` and `rain` orders.
- **Test statistic:** `5216525.0000` | **p-value:** `3.2699e-65` | **alpha:** `0.05`
- **Decision:** Rain significantly changes delivery times, so ETA promises and dispatch buffers should adjust during rainy weather.

### 2. Delivery Time Across the Five Cities
- **Test chosen:** Kruskal-Wallis test (following the normality check in step 1).
- **H0:** Delivery time is equal across Bengaluru, Mumbai, Delhi, Hyderabad, and Pune.
- **H1:** At least one city differs in delivery time.
- **Test statistic:** `2.9936` | **p-value:** `5.5890e-01` | **alpha:** `0.05`
- **Decision:** Delivery times do not differ significantly across the five cities, suggesting uniform baseline SLA expectations across regions.

### 3. Independence of `payment_mode` and `cancelled`
- **Test chosen:** Chi-square test of independence.
- **H0:** `payment_mode` and `cancelled` are independent.
- **H1:** `payment_mode` and `cancelled` are associated.
- **Test statistic (chi2):** `182.2249` (dof = `3`) | **p-value:** `2.9172e-39` | **alpha:** `0.05`
- **Decision:** Cancellation rates vary significantly by payment mode, but observational association does not prove payment method causes cancellation because unobserved confounders such as basket size, order urgency, or customer segment may drive both.

**Observed Frequencies (`payment_mode` x `cancelled`):**

| payment_mode | cancelled = 0 | cancelled = 1 |
| :--- | ---: | ---: |
| card | 1841 | 96 |
| cod | 1574 | 247 |
| upi | 4653 | 245 |
| wallet | 874 | 38 |

**Expected Frequencies (`payment_mode` x `cancelled`):**

| payment_mode | cancelled = 0 | cancelled = 1 |
| :--- | ---: | ---: |
| card | 1810.27 | 126.73 |
| cod | 1701.86 | 119.14 |
| upi | 4577.54 | 320.46 |
| wallet | 852.33 | 59.67 |

### 4. 95% Confidence Interval for Mean `delivery_time_min` & Error Definitions
- **95% Confidence Interval (`x_bar +/- 1.96 * s / sqrt(n)`, `n = 9568`):** `53.92 +/- 0.29` -> **`[53.62, 54.21]` minutes**.
- **Interpretation:** If we repeated the same sampling and interval procedure across many samples from this data-generating process, 95% of the resulting intervals would capture the true population mean delivery time.
- **Type I vs. Type II error in Test 1:** A Type I error would falsely conclude that rain alters delivery time when it actually has no effect (false positive), whereas a Type II error would miss a genuine effect of rain on delivery time (false negative).
