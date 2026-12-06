import numpy as np
import pandas as pd

<<<<<<< HEAD
import numpy as np
import pandas as pd

=======
>>>>>>> 498e69b (Complete Part A data cleaning and audit report)
VALID_CITIES = {"Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"}
CITY_MAP = {
    "bangalore": "Bengaluru",
    "bengaluru": "Bengaluru",
    "mumbai": "Mumbai",
    "delhi": "Delhi",
    "hyderabad": "Hyderabad",
    "pune": "Pune",
}
MISSING_AUDIT_COLS = ["distance_km", "prep_time_min", "rider_load", "weather"]


def _missing_cell_count(df: pd.DataFrame) -> int:
    return int(df[MISSING_AUDIT_COLS].isna().sum().sum())


def _parse_two_format_ts(series: pd.Series) -> pd.Series:
    s = series.astype(str).str.strip()
    iso_mask = s.str.match(r"^\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}$")
    dmy_mask = s.str.match(r"^\d{2}/\d{2}/\d{4}\s+\d{2}:\d{2}$")
    if not (iso_mask | dmy_mask).all():
        bad = s[~(iso_mask | dmy_mask)].head(5).tolist()
        raise ValueError(f"Unrecognised order_ts format examples: {bad}")

    parsed = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns]")
    if iso_mask.any():
        parsed.loc[iso_mask] = pd.to_datetime(s.loc[iso_mask], format="%Y-%m-%d %H:%M", errors="raise")
    if dmy_mask.any():
        parsed.loc[dmy_mask] = pd.to_datetime(s.loc[dmy_mask], format="%d/%m/%Y %H:%M", errors="raise")
    return parsed


def clean_orders(df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    log: list[dict] = [
        {"stage": "0_raw", "rows": len(df), "missing_cells": _missing_cell_count(df)}
    ]

    # Step 1: remove exact duplicate rows, keeping first occurrence
    out = df.drop_duplicates(keep="first").copy()
    log.append({"stage": "1_dedup", "rows": len(out), "missing_cells": _missing_cell_count(out)})

    # Step 2: standardise strings; replace literal "NA" in weather with np.nan
    out["city"] = (
        out["city"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map(CITY_MAP)
    )
    weather_clean = out["weather"].astype(str).str.strip()
    out["weather"] = np.where(
        out["weather"].isna() | (weather_clean.str.upper() == "NA") | (weather_clean == ""),
        np.nan,
        weather_clean.str.lower(),
    )
    for col in ["distance_km", "prep_time_min", "rider_load", "items"]:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    log.append({"stage": "2_standardise", "rows": len(out), "missing_cells": _missing_cell_count(out)})

    # Step 3: parse order_value_inr float and order_ts explicit two-format datetime
    val_str = (
        out["order_value_inr"]
        .astype(str)
        .str.replace("INR", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
    )
    out["order_value_inr"] = pd.to_numeric(val_str, errors="raise").astype(float)
    out["order_ts"] = _parse_two_format_ts(out["order_ts"])
    log.append({"stage": "3_types", "rows": len(out), "missing_cells": _missing_cell_count(out)})

    # Step 4: remove impossible values (items == 0 or distance_km < 0)
    valid_mask = (out["items"] != 0) & ~(out["distance_km"].notna() & (out["distance_km"] < 0))
    out = out.loc[valid_mask].reset_index(drop=True)
    log.append({"stage": "4_impossible_removed", "rows": len(out), "missing_cells": _missing_cell_count(out)})

    return out, log


def assert_clean_orders(df: pd.DataFrame) -> None:
    assert df.duplicated().sum() == 0, "Duplicate rows remain after cleaning"
    assert set(df["city"].dropna().unique()).issubset(VALID_CITIES), "Unexpected city values"
    assert df["city"].isna().sum() == 0, "Missing city values found"
    assert (df["items"] >= 1).all(), "Found items < 1"
    non_null_dist = df["distance_km"].dropna()
    assert (non_null_dist > 0).all(), "Found non-positive distance_km"
    assert df["order_ts"].isna().sum() == 0, "Unparsed order_ts found"
    min_ts = pd.Timestamp("2026-01-01 00:00")
    max_ts = pd.Timestamp("2026-04-30 23:59")
    assert ((df["order_ts"] >= min_ts) & (df["order_ts"] <= max_ts)).all(), "order_ts out of range"
    assert pd.api.types.is_float_dtype(df["order_value_inr"]), "order_value_inr is not float"


def flag_outliers(train_df: pd.DataFrame, test_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    q1 = float(train_df["order_value_inr"].quantile(0.25))
    q3 = float(train_df["order_value_inr"].quantile(0.75))
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    tr = train_df.copy()
    te = test_df.copy()
    tr["is_value_outlier"] = ((tr["order_value_inr"] < lower) | (tr["order_value_inr"] > upper)).astype(int)
    te["is_value_outlier"] = ((te["order_value_inr"] < lower) | (te["order_value_inr"] > upper)).astype(int)

    stats = {
        "q1": q1,
        "q3": q3,
        "iqr": iqr,
        "lower": lower,
        "upper": upper,
        "train_outliers": int(tr["is_value_outlier"].sum()),
        "test_outliers": int(te["is_value_outlier"].sum()),
    }
    return tr, te, stats


def impute_train_test(train_df: pd.DataFrame, test_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    tr = train_df.copy()
    te = test_df.copy()

    numeric_cols = tr.select_dtypes(include=[np.number]).columns.tolist()
    medians = {c: float(tr[c].median()) for c in numeric_cols}
    weather_mode = str(tr["weather"].mode(dropna=True).iloc[0])

    for c, med in medians.items():
        tr[c] = tr[c].fillna(med)
        te[c] = te[c].fillna(med)

    tr["weather"] = tr["weather"].fillna(weather_mode)
    te["weather"] = te["weather"].fillna(weather_mode)

    assert tr.isna().sum().sum() == 0, "Missing values remain in imputed train set"
    assert te.isna().sum().sum() == 0, "Missing values remain in imputed test set"
    return tr, te
<<<<<<< HEAD
=======

def _parse_two_format_ts(series: pd.Series) -> pd.Series:
    s = series.astype(str).str.strip()
    iso_mask = s.str.match(r"^\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}$")
    dmy_mask = s.str.match(r"^\d{2}/\d{2}/\d{4}\s+\d{2}:\d{2}$")
    if not (iso_mask | dmy_mask).all():
        bad = s[~(iso_mask | dmy_mask)].head(5).tolist()
        raise ValueError(f"Unrecognised order_ts format examples: {bad}")

    parsed = pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns]")
    if iso_mask.any():
        parsed.loc[iso_mask] = pd.to_datetime(s.loc[iso_mask], format="%Y-%m-%d %H:%M", errors="raise")
    if dmy_mask.any():
        parsed.loc[dmy_mask] = pd.to_datetime(s.loc[dmy_mask], format="%d/%m/%Y %H:%M", errors="raise")
    return parsed
>>>>>>> 498e69b (Complete Part A data cleaning and audit report)
