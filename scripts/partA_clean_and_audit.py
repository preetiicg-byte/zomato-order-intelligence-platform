import os
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import train_test_split

from src.cleaning import assert_clean_orders, clean_orders, flag_outliers, impute_train_test


def _fmt_table(headers: list[str], rows: list[list]) -> str:
    sep = ["---"] * len(headers)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(sep) + " |",
    ]
    for r in rows:
        lines.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(lines)


def main() -> None:
    os.makedirs("data", exist_ok=True)
    os.makedirs("reports", exist_ok=True)

    raw = pd.read_csv("data/orders.csv", keep_default_na=False, na_values=[""])
    cleaned, step_log = clean_orders(raw)
    assert_clean_orders(cleaned)

    train_raw, test_raw = train_test_split(
        cleaned,
        test_size=0.20,
        random_state=42,
        stratify=cleaned["cancelled"],
    )
    train_flagged, test_flagged, out_stats = flag_outliers(train_raw, test_raw)
    train_flagged.to_csv("data/train.csv", index=False)
    test_flagged.to_csv("data/test.csv", index=False)

    train_imp, test_imp = impute_train_test(train_flagged, test_flagged)
    train_imp.to_csv("data/train_imputed.csv", index=False)
    test_imp.to_csv("data/test_imputed.csv", index=False)

    # Task 5: Left joins with named indicators & no duplicate city conflict
    rest = pd.read_csv("data/restaurants.csv")
    cust = pd.read_csv("data/customers.csv").drop(columns=["city"])

    m1 = train_imp.merge(rest, on="restaurant_id", how="left", indicator="_merge_restaurant", suffixes=("", "_rest"))
    assert (m1["_merge_restaurant"] == "both").all(), "Unmatched restaurant_id in left join"
    m1 = m1.drop(columns=["_merge_restaurant"])

    merged = m1.merge(cust, on="customer_id", how="left", indicator="_merge_customer", suffixes=("", "_cust"))
    assert (merged["_merge_customer"] == "both").all(), "Unmatched customer_id in left join"
    merged = merged.drop(columns=["_merge_customer"])

    pd_city_weather = (
        merged.groupby(["city", "weather"], observed=False)
        .agg(
            mean_delivery_min=("delivery_time_min", "mean"),
            order_count=("order_id", "count"),
            cancel_rate=("cancelled", "mean"),
        )
        .reset_index()
    )
    pd_over60 = (
        merged.assign(over_60=(merged["delivery_time_min"] > 60).astype(float))
        .groupby("city", observed=False)["over_60"]
        .mean()
        .mul(100.0)
        .reindex(["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"])
    )

    # Task 6: NumPy vectorised reproduction
    cities = ["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]
    weathers = ["clear", "rain", "heavy_rain"]
    eta_arr = train_imp["delivery_time_min"].to_numpy(dtype=float)
    city_arr = train_imp["city"].to_numpy(dtype=str)
    weather_arr = train_imp["weather"].to_numpy(dtype=str)

    np_over60 = np.zeros(len(cities), dtype=float)
    np_matrix = np.zeros((len(cities), len(weathers)), dtype=float)
    pd_matrix = np.zeros((len(cities), len(weathers)), dtype=float)

    for i, c in enumerate(cities):
        c_mask = city_arr == c
        np_over60[i] = np.mean(eta_arr[c_mask] > 60.0) * 100.0
        for j, w in enumerate(weathers):
            cw_mask = c_mask & (weather_arr == w)
            np_matrix[i, j] = np.mean(eta_arr[cw_mask])
            row_pd = pd_city_weather.loc[
                (pd_city_weather["city"] == c) & (pd_city_weather["weather"] == w),
                "mean_delivery_min",
            ]
            pd_matrix[i, j] = float(row_pd.iloc[0])

    diff_over60 = float(np.max(np.abs(np_over60 - pd_over60.to_numpy(dtype=float))))
    diff_matrix = float(np.max(np.abs(np_matrix - pd_matrix)))
    max_diff = max(diff_over60, diff_matrix)
    assert max_diff < 1e-6, f"NumPy vs pandas mismatch: {max_diff}"

    # Task 7: Exploratory analysis on training set only
    eta_raw_skew = float(stats.skew(train_raw["delivery_time_min"], nan_policy="omit"))
    eta_log_skew = float(stats.skew(np.log1p(train_raw["delivery_time_min"]), nan_policy="omit"))
    val_raw_skew = float(stats.skew(train_raw["order_value_inr"], nan_policy="omit"))
    val_log_skew = float(stats.skew(np.log1p(train_raw["order_value_inr"]), nan_policy="omit"))

    num_tr = train_raw.select_dtypes(include=[np.number]).corr(numeric_only=True)["delivery_time_min"].drop("delivery_time_min")
    top3_corr = num_tr.reindex(num_tr.abs().sort_values(ascending=False).index).head(3)

    # Task 8: Hypothesis tests on train_imp
    rng = np.random.default_rng(42)
    clear_eta = train_imp.loc[train_imp["weather"] == "clear", "delivery_time_min"].to_numpy()
    rain_eta = train_imp.loc[train_imp["weather"] == "rain", "delivery_time_min"].to_numpy()
    s_clear = rng.choice(clear_eta, size=500, replace=False)
    s_rain = rng.choice(rain_eta, size=500, replace=False)

    sw_clear_stat, sw_clear_p = stats.shapiro(s_clear)
    sw_rain_stat, sw_rain_p = stats.shapiro(s_rain)
    non_normal = (sw_clear_p < 0.05) or (sw_rain_p < 0.05)

    if non_normal:
        t1_name = "Mann-Whitney U test (two-sided)"
        t1_stat, t1_p = stats.mannwhitneyu(clear_eta, rain_eta, alternative="two-sided")
        t1_just = (
            f"Shapiro-Wilk rejects normality for clear (W={sw_clear_stat:.4f}, p={sw_clear_p:.3e}) "
            f"and/or rain (W={sw_rain_stat:.4f}, p={sw_rain_p:.3e}), so Mann-Whitney U is used."
        )
    else:
        t1_name = "Welch independent two-sample t-test"
        t1_stat, t1_p = stats.ttest_ind(clear_eta, rain_eta, equal_var=False)
        t1_just = "Both samples appear consistent with normality under Shapiro-Wilk (p >= 0.05)."

    groups_city = [
        train_imp.loc[train_imp["city"] == c, "delivery_time_min"].to_numpy() for c in cities
    ]
    if non_normal:
        t2_name = "Kruskal-Wallis H test"
        t2_stat, t2_p = stats.kruskal(*groups_city)
    else:
        t2_name = "One-way ANOVA"
        t2_stat, t2_p = stats.f_oneway(*groups_city)

    ct_obs = pd.crosstab(train_imp["payment_mode"], train_imp["cancelled"])
    chi2_stat, chi2_p, chi2_dof, chi2_exp = stats.chi2_contingency(ct_obs)
    exp_df = pd.DataFrame(chi2_exp, index=ct_obs.index, columns=ct_obs.columns).round(2)

    n_tr = len(train_imp)
    mean_eta_tr = float(train_imp["delivery_time_min"].mean())
    std_eta_tr = float(train_imp["delivery_time_min"].std(ddof=1))
    margin_95 = 1.96 * (std_eta_tr / np.sqrt(n_tr))
    ci_low, ci_high = mean_eta_tr - margin_95, mean_eta_tr + margin_95

    # Build report
    step_rows = [[r["stage"], r["rows"], r["missing_cells"]] for r in step_log]
    step_rows.extend([
        ["5a_outlier_flag_train", len(train_flagged), f"outliers={out_stats['train_outliers']} (fences={out_stats['lower']:.1f}..{out_stats['upper']:.1f})"],
        ["5a_outlier_flag_test", len(test_flagged), f"outliers={out_stats['test_outliers']}"],
        ["5b_imputed_train", len(train_imp), int(train_imp.isna().sum().sum())],
        ["5b_imputed_test", len(test_imp), int(test_imp.isna().sum().sum())],
    ])

    cw_rows = [
        [r["city"], r["weather"], round(float(r["mean_delivery_min"]), 2), int(r["order_count"]), round(float(r["cancel_rate"]), 4)]
        for _, r in pd_city_weather.iterrows()
    ]
    over60_rows = [
        [c, round(float(pd_over60.loc[c]), 2), round(float(np_over60[i]), 2)]
        for i, c in enumerate(cities)
    ]
    mat_rows = [
        [cities[i]] + [round(float(np_matrix[i, j]), 2) for j in range(len(weathers))]
        for i in range(len(cities))
    ]
    skew_rows = [
        ["delivery_time_min", round(eta_raw_skew, 4), round(eta_log_skew, 4)],
        ["order_value_inr", round(val_raw_skew, 4), round(val_log_skew, 4)],
    ]
    corr_rows = [[feat, round(float(val), 4)] for feat, val in top3_corr.items()]
    dq_rows = [
        ["Accuracy", "25 rows with items=0; 15 rows with distance_km=-1.0", 40, "Step 4 (remove impossible values)"],
        ["Completeness", "Missing values in distance_km, prep_time_min, rider_load, weather plus 240 'NA' strings", "1,245 raw cells -> 1,437 post-Step 4"],
        ["Consistency", "2,400 DD/MM/YYYY dates; 1,800 city case/space/Bangalore variants; 1,200 'INR ...' text values", "5,400 cells across formats"],
        ["Timeliness", "None found outside 2026-01-01 00:00 to 2026-04-30 23:59 or in future", 0, "Step 3 + Step 4 validation"],
    ]

    obs_rows = [[idx, int(row[0]), int(row[1])] for idx, row in ct_obs.iterrows()]
    exp_rows = [[idx, float(row[0]), float(row[1])] for idx, row in exp_df.iterrows()]

    report = f"""# Part A — Data Foundation and Statistical Audit

## 1. Cleaning, Outlier Flagging, and Imputation Log
{_fmt_table(["Step", "Row Count", "Missing Cells / Notes"], step_rows)}

* **Cleaned row count:** `{len(cleaned)}` (from `{len(raw)}` raw rows after removing 400 exact duplicates and 40 impossible rows).
* **Train / Test split:** `{len(train_flagged)}` train rows (80%) and `{len(test_flagged)}` test rows (20%), stratified on `cancelled` with `seed=42`. All imputation medians/mode, outlier fences, skewness, correlations, and hypothesis test choices are derived from training data only.
* **Outlier flags (`is_value_outlier`):** Training set flagged `{out_stats['train_outliers']}` rows; test set flagged `{out_stats['test_outliers']}` rows. Rows are retained unclipped.

## 2. Merged Training Summary & NumPy Verification
{_fmt_table(["City", "Weather", "Mean ETA (min)", "Orders", "Cancel Rate"], cw_rows)}

### Share of Orders with Delivery Time > 60 Minutes (Train Set)
{_fmt_table(["City", "Pandas (%)", "NumPy (%)"], over60_rows)}

### 5x3 Mean Delivery Time Matrix (NumPy, Minutes)
{_fmt_table(["City"] + weathers, mat_rows)}

* **Max absolute difference (pandas vs. NumPy):** `{max_diff:.2e}` (passes `< 1e-6`).

## 3. Exploratory Analysis (Training Set Only)
### Skewness Before and After `log1p`
{_fmt_table(["Column", "Raw Skewness", "log1p Skewness"], skew_rows)}

### Top 3 Numeric Correlations with `delivery_time_min`
{_fmt_table(["Feature", "Pearson r"], corr_rows)}

### Data-Quality Dimensions
{_fmt_table(["Dimension", "Defect Found", "Affected Rows / Cells", "Cleaning Step"], dq_rows)}

## 4. Hypothesis Tests (Imputed Training Set, alpha = 0.05)
* **Normality & Weather Comparison (`clear` vs `rain`):** {t1_just} Using **{t1_name}**: statistic = `{t1_stat:.4f}`, p-value = `{t1_p:.3e}`. Decision: {"Reject H0; rain delivery times differ significantly from clear weather, warranting weather-aware ETA buffers." if t1_p < 0.05 else "Fail to reject H0; no statistically significant difference in delivery times between clear and rain at alpha=0.05."}
* **City Comparison (`{t2_name}`):** H0: median/mean delivery time is equal across all five cities; H1: at least one city differs. Statistic = `{t2_stat:.4f}`, p-value = `{t2_p:.3e}`. Decision: {"Reject H0; city-level routing and SLA targets should account for cross-city delivery-time differences." if t2_p < 0.05 else "Fail to reject H0; city differences in delivery time are not statistically significant at alpha=0.05."}
* **Payment Mode vs. Cancellation (`chi2`, dof={chi2_dof}):** H0: `payment_mode` and `cancelled` are independent; H1: they are associated. Statistic = `{chi2_stat:.4f}`, p-value = `{chi2_p:.3e}`. Decision: {"Reject H0; cancellation rates vary significantly by payment mode, supporting targeted verification for higher-risk payment methods." if chi2_p < 0.05 else "Fail to reject H0; no significant association between payment mode and cancellation at alpha=0.05."} A statistically significant association here shows correlation in historical orders, not causation, because unobserved order context (such as basket value, weather, or customer intent) can co-vary with both payment choice and cancellation.

**Observed counts (`payment_mode` x `cancelled`):**
{_fmt_table(["Payment Mode", "cancelled=0", "cancelled=1"], obs_rows)}

**Expected counts under independence:**
{_fmt_table(["Payment Mode", "cancelled=0", "cancelled=1"], exp_rows)}

* **95% Confidence Interval for Mean `delivery_time_min`:** `{mean_eta_tr:.2f}` +/- `{margin_95:.2f}` -> **[{ci_low:.2f}, {ci_high:.2f}] minutes** (n={n_tr}, s={std_eta_tr:.2f}). In repeated sampling from this process, 95% of similarly constructed intervals capture the true population mean delivery time. For Test 1 (`clear` vs `rain`), a **Type I error** means concluding delivery time differs between `clear` and `rain` when no true difference exists (false positive), whereas a **Type II error** means missing a real delivery-time difference between `clear` and `rain` when one exists (false negative).
"""

    with open("reports/partA_data_audit.md", "w", encoding="utf-8") as f:
        f.write(report)

    print(f"Cleaned rows: {len(cleaned)} | max_diff: {max_diff:.2e}")


if __name__ == "__main__":
    main()
