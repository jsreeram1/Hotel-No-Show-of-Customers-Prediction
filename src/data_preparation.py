import logging
from pathlib import Path
import re
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

logger = logging.getLogger(__name__)

DAYS_IN_MONTH = {
    1: 31, 2: 28, 3: 31, 4: 30, 5: 31, 6: 30,
    7: 31, 8: 31, 9: 30, 10: 31, 11: 30, 12: 31,
}


def validate_config(config: dict) -> None:
    """Validate required sections and keys in the YAML configuration."""
    for section in ["paths", "data", "training", "models"]:
        if section not in config:
            raise ValueError(f"Missing required config section: '{section}'")
    for key in ["target_col", "id_col", "numeric_cols", "categorical_cols"]:
        if key not in config["data"]:
            raise ValueError(f"Missing required key '{key}' under config['data']")


def validate_schema(df: pd.DataFrame, config: dict, is_training: bool = True) -> None:
    """Verify expected raw columns exist before preprocessing."""
    raw_required = [
        "branch", "booking_month", "arrival_month", "arrival_day",
        "checkout_month", "checkout_day", "country", "first_time",
        "room", "price", "platform", "num_adults", "num_children",
    ]
    if is_training:
        raw_required.append(config["data"]["target_col"])

    missing = [col for col in raw_required if col not in df.columns]
    if missing:
        raise ValueError(f"Input dataset is missing required schema columns: {missing}")


def load_raw_data(filepath: str | Path) -> pd.DataFrame:
    """Load CSV or Excel dataset safely with stripped column headers."""
    path = Path(filepath)
    if not path.exists():
        alt_path = path.with_suffix(".xlsx" if path.suffix.lower() == ".csv" else ".csv")
        if alt_path.exists():
            path = alt_path
        else:
            raise FileNotFoundError(f"Dataset not found at: {path.resolve()}")

    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path)
    elif path.suffix.lower() in {".xlsx", ".xls"}:
        df = pd.read_excel(path)
    else:
        raise ValueError(f"Unsupported file format: {path.suffix}")

    df.columns = [col.strip() for col in df.columns]
    logger.info(
        "Loaded '%s' | shape=%s | total_missing_cells=%d",
        path.name,
        df.shape,
        int(df.isna().sum().sum()),
    )
    return df


def _parse_currency_price(series: pd.Series, usd_to_sgd_rate: float) -> tuple[pd.Series, pd.Series]:
    """Parse mixed currency strings ('SGD$ 492.00', 'USD$ 665.00') into standardized SGD amounts."""
    currencies = []
    sgd_prices = []

    for val in series:
        if pd.isna(val):
            currencies.append("unknown")
            sgd_prices.append(np.nan)
            continue

        text = str(val).strip().upper()
        if not text or text in {"NAN", "NONE"}:
            currencies.append("unknown")
            sgd_prices.append(np.nan)
            continue

        curr = "USD" if "USD" in text else ("SGD" if "SGD" in text else "other")
        match = re.search(r"[-+]?\d*\.?\d+", text.replace(",", ""))
        if match:
            amount = float(match.group())
            if amount <= 0:
                sgd_prices.append(np.nan)
            else:
                sgd_prices.append(amount * usd_to_sgd_rate if curr == "USD" else amount)
        else:
            sgd_prices.append(np.nan)
        currencies.append(curr)

    return pd.Series(sgd_prices, index=series.index, dtype=float), pd.Series(currencies, index=series.index)


def _compute_stay_duration(arr_m: pd.Series, arr_d: pd.Series, out_m: pd.Series, out_d: pd.Series) -> pd.Series:
    """Estimate stay length in days across month boundaries."""
    durations = []
    for am, ad, om, od in zip(arr_m, arr_d, out_m, out_d):
        if pd.isna(am) or pd.isna(ad) or pd.isna(om) or pd.isna(od):
            durations.append(np.nan)
            continue
        am_i, ad_i, om_i, od_i = int(am), int(ad), int(om), int(od)
        if am_i == om_i:
            diff = od_i - ad_i
        else:
            days_in_arr = DAYS_IN_MONTH.get(am_i, 30)
            diff = (days_in_arr - ad_i) + od_i
        durations.append(float(diff) if diff >= 0 else np.nan)
    return pd.Series(durations, index=arr_m.index, dtype=float)


def clean_hotel_data(
    df: pd.DataFrame,
    config: dict,
    is_training: bool = True,
) -> tuple[pd.DataFrame, pd.Series | None]:
    """Clean hotel booking anomalies, standardize currency/word-numbers, and engineer features."""
    validate_schema(df, config, is_training=is_training)
    df = df.copy()
    initial_rows = len(df)
    id_col = config["data"]["id_col"]
    target_col = config["data"]["target_col"]
    word_map = config["data"].get("word_number_map", {})
    month_map = config["data"].get("month_map", {})
    usd_rate = float(config["data"].get("usd_to_sgd_rate", 1.35))

    # 1. Deduplicate by booking_id
    if id_col in df.columns:
        df = df.drop_duplicates(subset=[id_col], keep="first").reset_index(drop=True)
        logger.info("Deduplicated bookings (%s): %d -> %d rows", id_col, initial_rows, len(df))

    booking_ids = df[id_col].copy() if id_col in df.columns else None

    # 2. Parse mixed currency price strings into numeric SGD + currency indicator
    df["price_sgd"], df["price_currency"] = _parse_currency_price(df["price"], usd_rate)

    # 3. Clean word-numbers in guest count columns ('one' -> 1, 'two' -> 2)
    for col in ["num_adults", "num_children"]:
        cleaned_str = df[col].astype(str).str.strip().str.lower()
        mapped = cleaned_str.map(lambda x: word_map.get(x, x))
        df[col] = pd.to_numeric(mapped, errors="coerce")
        df.loc[df[col] < 0, col] = np.nan

    # 4. Coerce day columns
    for col in ["arrival_day", "checkout_day"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df.loc[(df[col] < 1) | (df[col] > 31), col] = np.nan

    # 5. Map month names to numbers (1-12) and engineer temporal & guest features
    b_month = df["booking_month"].astype(str).str.strip().str.lower().map(month_map)
    a_month = df["arrival_month"].astype(str).str.strip().str.lower().map(month_map)
    c_month = df["checkout_month"].astype(str).str.strip().str.lower().map(month_map)

    df["arrival_month_num"] = a_month
    df["lead_time_months"] = (a_month - b_month) % 12
    df["stay_duration_days"] = _compute_stay_duration(a_month, df["arrival_day"], c_month, df["checkout_day"])
    df["total_guests"] = df["num_adults"].fillna(0) + df["num_children"].fillna(0)
    df["price_per_person"] = df["price_sgd"] / df["total_guests"].replace(0, np.nan)
    df["branch_x_platform"] = (
        df["branch"].fillna("unknown").astype(str).str.strip().str.lower()
        + "_"
        + df["platform"].fillna("unknown").astype(str).str.strip().str.lower()
    )

    # 6. Standardize categorical strings
    for col in config["data"]["categorical_cols"]:
        if col in df.columns:
            df[col] = (
                df[col]
                .fillna("unknown")
                .astype(str)
                .str.strip()
                .str.lower()
                .replace({"nan": "unknown", "none": "unknown", "": "unknown"})
            )

    # 7. Validate target column during training
    if is_training and target_col in df.columns:
        df[target_col] = pd.to_numeric(df[target_col], errors="coerce")
        valid_mask = df[target_col].isin([0, 1])
        df = df.loc[valid_mask].reset_index(drop=True)
        if booking_ids is not None:
            booking_ids = booking_ids.loc[valid_mask].reset_index(drop=True)
        df[target_col] = df[target_col].astype(int)
        logger.info("Cleaned target '%s' distribution: %s (total=%d)", target_col, df[target_col].value_counts().to_dict(), len(df))

    # 8. Drop raw identifier and unparsed columns
    cols_to_drop = [c for c in config["data"]["drop_cols"] if c in df.columns]
    df = df.drop(columns=cols_to_drop)

    return df, booking_ids


def build_preprocessor(config: dict) -> ColumnTransformer:
    """Build leak-free preprocessing pipeline for numeric, categorical, and engineered features."""
    engineered_numeric = [
        "price_sgd", "arrival_month_num", "lead_time_months",
        "stay_duration_days", "total_guests", "price_per_person",
    ]
    engineered_categorical = ["branch_x_platform"]

    numeric_features: list[str] = list(config["data"]["numeric_cols"]) + engineered_numeric
    categorical_features: list[str] = list(config["data"]["categorical_cols"]) + engineered_categorical

    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="constant", fill_value="unknown")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ],
        remainder="drop",
    )


def split_features_target(df: pd.DataFrame, target_col: str) -> tuple[pd.DataFrame, pd.Series]:
    """Separate feature matrix X and target vector y."""
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in DataFrame.")
    return df.drop(columns=[target_col]), df[target_col]
