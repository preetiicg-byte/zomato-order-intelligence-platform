# Part A — Data Foundation and Statistical Audit

## 1. Cleaning, Outlier Flagging, and Imputation Log
| Step | Row Count | Missing Cells / Notes |
| --- | --- | --- |
| 0_raw | 12400 | 1245 |
| 1_dedup | 12000 | 1200 |
| 2_standardise | 12000 | 1440 |
| 3_types | 12000 | 1440 |
| 4_impossible_removed | 11960 | 1437 |
| 5a_outlier_flag_train | 9568 | outliers=124 (fences=-589.0..2059.0) |
| 5a_outlier_flag_test | 2392 | outliers=30 |
| 5b_imputed_train | 9568 | 0 |
| 5b_imputed_test | 2392 | 0 |

* **Cleaned row count:** `11960` (from `12400` raw rows after removing 400 exact duplicates and 40 impossible rows).
* **Train / Test split:** `9568` train rows (80%) and `2392` test rows (20%), stratified on `cancelled` with `seed=42`. All imputation medians/mode, outlier fences, skewness, correlations, and hypothesis test choices are derived from training data only.
* **Outlier flags (`is_value_outlier`):** Training set flagged `124` rows; test set flagged `30` rows. Rows are retained unclipped.

## 2. Merged Training Summary & NumPy Verification
| City | Weather | Mean ETA (min) | Orders | Cancel Rate |
| --- | --- | --- | --- | --- |
| Bengaluru | clear | 51.68 | 1332 | 0.0593 |
| Bengaluru | heavy_rain | 65.62 | 140 | 0.1643 |
| Bengaluru | rain | 57.99 | 420 | 0.0524 |
| Delhi | clear | 51.39 | 1304 | 0.0521 |
| Delhi | heavy_rain | 64.71 | 149 | 0.1342 |
| Delhi | rain | 57.21 | 409 | 0.0465 |
| Hyderabad | clear | 51.42 | 1249 | 0.0568 |
| Hyderabad | heavy_rain | 65.84 | 119 | 0.1176 |
| Hyderabad | rain | 56.65 | 365 | 0.063 |
| Mumbai | clear | 51.5 | 1502 | 0.0732 |
| Mumbai | heavy_rain | 64.61 | 186 | 0.1344 |
| Mumbai | rain | 58.15 | 431 | 0.0742 |
| Pune | clear | 51.62 | 1372 | 0.051 |
| Pune | heavy_rain | 67.69 | 162 | 0.1605 |
| Pune | rain | 57.22 | 428 | 0.0561 |

### Share of Orders with Delivery Time > 60 Minutes (Train Set)
| City | Pandas (%) | NumPy (%) |
| --- | --- | --- |
| Bengaluru | 30.29 | 30.29 |
| Mumbai | 30.11 | 30.11 |
| Delhi | 30.72 | 30.72 |
| Hyderabad | 29.2 | 29.2 |
| Pune | 30.02 | 30.02 |

### 5x3 Mean Delivery Time Matrix (NumPy, Minutes)
| City | clear | rain | heavy_rain |
| --- | --- | --- | --- |
| Bengaluru | 51.68 | 57.99 | 65.62 |
| Mumbai | 51.5 | 58.15 | 64.61 |
| Delhi | 51.39 | 57.21 | 64.71 |
| Hyderabad | 51.42 | 56.65 | 65.84 |
| Pune | 51.62 | 57.22 | 67.69 |

* **Max absolute difference (pandas vs. NumPy):** `1.42e-14` (passes `< 1e-6`).

## 3. Exploratory Analysis (Training Set Only)
### Skewness Before and After `log1p`
| Column | Raw Skewness | log1p Skewness |
| --- | --- | --- |
| delivery_time_min | 0.7171 | -0.073 |
| order_value_inr | 10.5761 | 0.6739 |

### Top 3 Numeric Correlations with `delivery_time_min`
| Feature | Pearson r |
| --- | --- |
| distance_km | 0.7975 |
| prep_time_min | 0.3759 |
| rider_load | 0.1939 |

### Data-Quality Dimensions
| Dimension | Defect Found | Affected Rows / Cells | Cleaning Step |
| --- | --- | --- | --- |
| Accuracy | 25 rows with items=0; 15 rows with distance_km=-1.0 | 40 | Step 4 (remove impossible values) |
| Completeness | Missing values in distance_km, prep_time_min, rider_load, weather plus 240 'NA' strings | 1,245 raw cells -> 1,437 post-Step 4 |
| Consistency | 2,400 DD/MM/YYYY dates; 1,800 city case/space/Bangalore variants; 1,200 'INR ...' text values | 5,400 cells across formats |
| Timeliness | None found outside 2026-01-01 00:00 to 2026-04-30 23:59 or in future | 0 | Step 3 + Step 4 validation |

## 4. Hypothesis Tests (Imputed Training Set, alpha = 0.05)
* **Normality & Weather Comparison (`clear` vs `rain`):** Shapiro-Wilk rejects normality for clear (W=0.9619, p=4.314e-10) and/or rain (W=0.9763, p=3.071e-07), so Mann-Whitney U is used. Using **Mann-Whitney U test (two-sided)**: statistic = `5216525.0000`, p-value = `3.270e-65`. Decision: Reject H0; rain delivery times differ significantly from clear weather, warranting weather-aware ETA buffers.
* **City Comparison (`Kruskal-Wallis H test`):** H0: median/mean delivery time is equal across all five cities; H1: at least one city differs. Statistic = `2.9936`, p-value = `5.589e-01`. Decision: Fail to reject H0; city differences in delivery time are not statistically significant at alpha=0.05.
* **Payment Mode vs. Cancellation (`chi2`, dof=3):** H0: `payment_mode` and `cancelled` are independent; H1: they are associated. Statistic = `182.2249`, p-value = `2.917e-39`. Decision: Reject H0; cancellation rates vary significantly by payment mode, supporting targeted verification for higher-risk payment methods. A statistically significant association here shows correlation in historical orders, not causation, because unobserved order context (such as basket value, weather, or customer intent) can co-vary with both payment choice and cancellation.

**Observed counts (`payment_mode` x `cancelled`):**
| Payment Mode | cancelled=0 | cancelled=1 |
| --- | --- | --- |
| card | 1841 | 96 |
| cod | 1574 | 247 |
| upi | 4653 | 245 |
| wallet | 874 | 38 |

**Expected counts under independence:**
| Payment Mode | cancelled=0 | cancelled=1 |
| --- | --- | --- |
| card | 1810.27 | 126.73 |
| cod | 1701.86 | 119.14 |
| upi | 4577.54 | 320.46 |
| wallet | 852.33 | 59.67 |

* **95% Confidence Interval for Mean `delivery_time_min`:** `53.92` +/- `0.29` -> **[53.62, 54.21] minutes** (n=9568, s=14.56). In repeated sampling from this process, 95% of similarly constructed intervals capture the true population mean delivery time. For Test 1 (`clear` vs `rain`), a **Type I error** means concluding delivery time differs between `clear` and `rain` when no true difference exists (false positive), whereas a **Type II error** means missing a real delivery-time difference between `clear` and `rain` when one exists (false negative).
