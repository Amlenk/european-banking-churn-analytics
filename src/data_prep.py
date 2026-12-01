"""Data ingestion, validation and deterministic segmentation.

Pipeline:
    load_raw -> validate_schema -> drop_non_informative -> add_segments -> add_engineered_features

Every segment boundary is fixed (no fitted parameters) except two dataset-level
quantiles used for *descriptive* analytics only:
    * BalanceSegment: median of non-zero balances
    * HighValueFlag:  75th percentile of Balance over the full dataset
These two are deliberately excluded from the model feature set (see
``MODEL_SAFE_FEATURES``) so no cross-row statistic leaks into cross-validation.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = ROOT / "data" / "European_Bank.csv"

TARGET = "Exited"

REQUIRED_COLUMNS: dict[str, str] = {
    "Year": "int",
    "CustomerId": "int",
    "Surname": "str",
    "CreditScore": "int",
    "Geography": "str",
    "Gender": "str",
    "Age": "int",
    "Tenure": "int",
    "Balance": "float",
    "NumOfProducts": "int",
    "HasCrCard": "int",
    "IsActiveMember": "int",
    "EstimatedSalary": "float",
    "Exited": "int",
}
BINARY_COLUMNS = ["HasCrCard", "IsActiveMember", TARGET]
IDENTIFIER_COLUMNS = ["CustomerId", "Surname"]
VALID_GEOGRAPHIES = ["France", "Spain", "Germany"]
VALID_GENDERS = ["Female", "Male"]

# Ordered category labels (used for consistent sorting in tables and charts)
AGE_GROUPS = ["<30", "30-45", "46-60", "60+"]
CREDIT_BANDS = ["Low", "Medium", "High"]
TENURE_GROUPS = ["New", "Mid-term", "Long-term"]
BALANCE_SEGMENTS = ["Zero-balance", "Low-balance", "High-balance"]

SEGMENT_DIMENSIONS = {
    "Geography": VALID_GEOGRAPHIES,
    "AgeGroup": AGE_GROUPS,
    "CreditScoreBand": CREDIT_BANDS,
    "TenureGroup": TENURE_GROUPS,
    "BalanceSegment": BALANCE_SEGMENTS,
}


class SchemaValidationError(ValueError):
    """Raised when the input data violates the expected schema."""


# --------------------------------------------------------------------------- #
# Ingestion & validation
# --------------------------------------------------------------------------- #
def load_raw(path: str | Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    df = pd.read_csv(path)
    logger.info("Loaded %s rows x %s cols from %s", *df.shape, path.name)
    return df


def validate_schema(df: pd.DataFrame) -> pd.DataFrame:
    """Validate columns, dtypes, binary flags, target and value domains.

    Returns the frame unchanged on success; raises SchemaValidationError otherwise.
    """
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise SchemaValidationError(f"Missing required columns: {missing}")

    nulls = df[list(REQUIRED_COLUMNS)].isna().sum()
    if nulls.any():
        raise SchemaValidationError(f"Null values found: {nulls[nulls > 0].to_dict()}")

    for col, kind in REQUIRED_COLUMNS.items():
        s = df[col]
        if kind in ("int", "float") and not pd.api.types.is_numeric_dtype(s):
            raise SchemaValidationError(f"Column {col} must be numeric, got {s.dtype}")
        if kind == "int" and not np.all(np.equal(np.mod(s, 1), 0)):
            raise SchemaValidationError(f"Column {col} must hold integer values")

    for col in BINARY_COLUMNS:
        bad = set(df[col].unique()) - {0, 1}
        if bad:
            role = "Target" if col == TARGET else "Binary column"
            raise SchemaValidationError(f"{role} {col} has non-binary values: {sorted(bad)}")
    if df[TARGET].nunique() < 2:
        raise SchemaValidationError("Target has a single class; cannot model churn")

    bad_geo = set(df["Geography"].unique()) - set(VALID_GEOGRAPHIES)
    if bad_geo:
        raise SchemaValidationError(f"Unexpected Geography values: {sorted(bad_geo)}")
    bad_gender = set(df["Gender"].unique()) - set(VALID_GENDERS)
    if bad_gender:
        raise SchemaValidationError(f"Unexpected Gender values: {sorted(bad_gender)}")

    range_checks = {
        "Age": (18, 120),
        "Tenure": (0, 10),
        "CreditScore": (300, 900),
        "NumOfProducts": (1, 4),
    }
    for col, (lo, hi) in range_checks.items():
        if df[col].min() < lo or df[col].max() > hi:
            raise SchemaValidationError(f"{col} outside [{lo}, {hi}]")
    for col in ("Balance", "EstimatedSalary"):
        if (df[col] < 0).any():
            raise SchemaValidationError(f"{col} has negative values")

    if df["CustomerId"].duplicated().any():
        raise SchemaValidationError("Duplicate CustomerId values")

    logger.info("Schema validation passed (%d rows)", len(df))
    return df


def drop_non_informative(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, str]]:
    """Drop zero-variance columns and identifiers, logging the reason for each."""
    dropped: dict[str, str] = {}
    for col in df.columns:
        if col == TARGET:
            continue
        if df[col].nunique(dropna=False) <= 1:
            dropped[col] = f"zero variance (constant value {df[col].iloc[0].item() if hasattr(df[col].iloc[0], 'item') else df[col].iloc[0]})"
    for col in IDENTIFIER_COLUMNS:
        if col in df.columns:
            dropped[col] = "identifier (no predictive / analytical signal; leakage & PII risk)"
    for col, reason in dropped.items():
        logger.info("Dropping column %-12s -> %s", col, reason)
    return df.drop(columns=list(dropped)), dropped


# --------------------------------------------------------------------------- #
# Deterministic segmentation
# --------------------------------------------------------------------------- #
def age_group(age: pd.Series) -> pd.Series:
    # <30 | 30-45 | 46-60 | 60+ (i.e. 61 and above, since 60 sits in 46-60)
    bins = [-np.inf, 29, 45, 60, np.inf]
    return pd.cut(age, bins=bins, labels=AGE_GROUPS, right=True).astype(str)


def credit_score_band(score: pd.Series) -> pd.Series:
    # Low <580 | Medium 580-739 | High >=740
    bins = [-np.inf, 580, 740, np.inf]
    return pd.cut(score, bins=bins, labels=CREDIT_BANDS, right=False).astype(str)


def tenure_group(tenure: pd.Series) -> pd.Series:
    # New 0-2 | Mid-term 3-6 | Long-term 7-10
    bins = [-np.inf, 2, 6, np.inf]
    return pd.cut(tenure, bins=bins, labels=TENURE_GROUPS, right=True).astype(str)


def balance_segment(balance: pd.Series, nonzero_median: float | None = None) -> tuple[pd.Series, float]:
    if nonzero_median is None:
        nonzero_median = float(balance[balance > 0].median())
    seg = np.select(
        [balance == 0, balance <= nonzero_median],
        ["Zero-balance", "Low-balance"],
        default="High-balance",
    )
    return pd.Series(seg, index=balance.index), nonzero_median


def add_segments(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, float]]:
    out = df.copy()
    out["AgeGroup"] = age_group(out["Age"])
    out["CreditScoreBand"] = credit_score_band(out["CreditScore"])
    out["TenureGroup"] = tenure_group(out["Tenure"])
    out["BalanceSegment"], median_nz = balance_segment(out["Balance"])
    return out, {"balance_nonzero_median": median_nz}


# --------------------------------------------------------------------------- #
# Feature engineering
# --------------------------------------------------------------------------- #
def add_rowwise_features(df: pd.DataFrame) -> pd.DataFrame:
    """Features computed from a single row only (safe for modelling)."""
    out = df.copy()
    out["BalanceToSalaryRatio"] = out["Balance"] / out["EstimatedSalary"].clip(lower=1.0)
    # Tenure can be 0, so use (Tenure + 1) as the denominator.
    out["ProductsPerTenure"] = out["NumOfProducts"] / (out["Tenure"] + 1)
    out["IsZeroBalance"] = (out["Balance"] == 0).astype(int)
    return out


def add_engineered_features(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, float]]:
    out = add_rowwise_features(df)
    p75 = float(out["Balance"].quantile(0.75))
    out["HighValueFlag"] = (out["Balance"] >= p75).astype(int)
    return out, {"balance_p75_full_dataset": p75}


# Features the model is allowed to see: raw attributes + row-wise engineered features.
# Excludes target, identifiers, constant Year, and dataset-quantile-derived
# HighValueFlag / BalanceSegment (avoid cross-fold leakage of distribution stats).
MODEL_NUMERIC_FEATURES = [
    "CreditScore", "Age", "Tenure", "Balance", "NumOfProducts", "HasCrCard",
    "IsActiveMember", "EstimatedSalary", "BalanceToSalaryRatio",
    "ProductsPerTenure", "IsZeroBalance",
]
MODEL_CATEGORICAL_FEATURES = ["Geography", "Gender"]
MODEL_SAFE_FEATURES = MODEL_NUMERIC_FEATURES + MODEL_CATEGORICAL_FEATURES
FORBIDDEN_MODEL_COLUMNS = {TARGET, "CustomerId", "Surname", "Year", "HighValueFlag", "BalanceSegment"}


def prepare(path: str | Path = DEFAULT_DATA_PATH) -> tuple[pd.DataFrame, dict]:
    """Full deterministic preparation. Returns (analytic frame, metadata)."""
    raw = load_raw(path)
    validate_schema(raw)
    clean, dropped = drop_non_informative(raw)
    seg, seg_meta = add_segments(clean)
    feat, feat_meta = add_engineered_features(seg)
    meta = {
        "n_rows": int(len(feat)),
        "n_raw_columns": int(raw.shape[1]),
        "dropped_columns": dropped,
        "thresholds": {**seg_meta, **feat_meta},
        "segment_rules": {
            "AgeGroup": "<30: age<=29 | 30-45 | 46-60 | 60+: age>=61",
            "CreditScoreBand": "Low <580 | Medium 580-739 | High >=740",
            "TenureGroup": "New 0-2 | Mid-term 3-6 | Long-term 7-10",
            "BalanceSegment": "Zero ==0 | Low 0<x<=median(non-zero) | High >median(non-zero)",
            "HighValueFlag": "Balance >= 75th percentile of full dataset",
            "ProductsPerTenure": "NumOfProducts / (Tenure + 1)",
            "BalanceToSalaryRatio": "Balance / EstimatedSalary",
        },
    }
    return feat, meta


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
    frame, info = prepare()
    print(frame.head())
    print(info)
