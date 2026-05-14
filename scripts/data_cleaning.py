"""
Data cleaning pipeline for readmission data.

Steps:
- Load CSV
- Inspect missing values and duplicates
- Fix data types
- Normalize categorical strings
- Validate ranges
- Optional derived columns

Usage (from project root):
    python scripts/data_cleaning.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.config import CLEAN_DATA_PATH, RAW_DATA_PATH  # noqa: E402


def load_raw(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Load the raw dataset; raise a helpful error if missing."""
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Run: python scripts/generate_synthetic_data.py"
        )
    return pd.read_csv(path)


def report_quality(df: pd.DataFrame) -> None:
    """Print missing counts, duplicate rows, and basic dtypes."""
    print("=== Missing values per column ===")
    miss = df.isna().sum().sort_values(ascending=False)
    print(miss[miss > 0].to_string() if miss.max() > 0 else "No missing values.")
    print("\n=== Duplicate rows (all columns) ===", df.duplicated().sum())
    print("\n=== Duplicate Patient_ID ===", df["Patient_ID"].duplicated().sum())
    print("\n=== dtypes ===")
    print(df.dtypes.to_string())


def clean_gender(series: pd.Series) -> pd.Series:
    s = series.astype(str).str.strip().str.upper()
    mapping = {
        "M": "M",
        "MALE": "M",
        "F": "F",
        "FEMALE": "F",
        "OTHER": "Other",
        "UNKNOWN": "Unknown",
    }
    return s.map(mapping).fillna(series)


def clean_insurance(series: pd.Series) -> pd.Series:
    s = series.astype(str).str.strip().str.title()
    mapping = {
        "Medicare": "Medicare",
        "Medicaid": "Medicaid",
        "Private": "Private",
        "Self-Pay": "Self-pay",
        "Self Pay": "Self-pay",
        "Unknown": "Unknown",
    }
    return s.map(lambda x: mapping.get(x, x))


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Return a cleaned copy of the dataframe."""
    out = df.copy()

    # Drop exact duplicate rows
    out = out.drop_duplicates()

    # Resolve duplicate Patient_ID: keep first occurrence
    out = out.drop_duplicates(subset=["Patient_ID"], keep="first")

    # Age: coerce to numeric, impute median for missing
    out["Age"] = pd.to_numeric(out["Age"], errors="coerce")
    median_age = out["Age"].median()
    out["Age"] = out["Age"].fillna(median_age)
    out["Age"] = out["Age"].round().astype(int)
    out.loc[(out["Age"] < 0) | (out["Age"] > 110), "Age"] = int(median_age)

    out["Gender"] = clean_gender(out["Gender"])
    valid_g = {"M", "F", "Other", "Unknown"}
    out.loc[~out["Gender"].isin(valid_g), "Gender"] = "Unknown"

    out["Diagnosis_Category"] = out["Diagnosis_Category"].astype(str).str.strip()
    out["Diagnosis_Code"] = out["Diagnosis_Code"].astype(str).str.strip().str.upper()

    out["Length_of_Stay"] = pd.to_numeric(out["Length_of_Stay"], errors="coerce").fillna(1)
    out["Length_of_Stay"] = out["Length_of_Stay"].clip(lower=1).round().astype(int)

    out["Prior_Visits"] = pd.to_numeric(out["Prior_Visits"], errors="coerce").fillna(0)
    out["Prior_Visits"] = out["Prior_Visits"].clip(lower=0).round().astype(int)

    out["Discharge_Disposition"] = out["Discharge_Disposition"].astype(str).str.strip()
    out["Insurance_Type"] = clean_insurance(out["Insurance_Type"])

    out["Number_of_Medications"] = pd.to_numeric(out["Number_of_Medications"], errors="coerce").fillna(0)
    out["Number_of_Medications"] = out["Number_of_Medications"].clip(lower=0).round().astype(int)

    out["Chronic_Condition"] = out["Chronic_Condition"].astype(str).str.strip().str.title()
    out.loc[~out["Chronic_Condition"].isin(["Yes", "No"]), "Chronic_Condition"] = "No"

    out["Lab_Abnormal_Flag"] = pd.to_numeric(out["Lab_Abnormal_Flag"], errors="coerce").fillna(0)
    out["Lab_Abnormal_Flag"] = out["Lab_Abnormal_Flag"].round().astype(int).clip(0, 1)

    out["Readmitted_30_Days"] = pd.to_numeric(out["Readmitted_30_Days"], errors="coerce").fillna(0)
    out["Readmitted_30_Days"] = out["Readmitted_30_Days"].round().astype(int).clip(0, 1)

    # Derived columns
    out["Age_Group"] = pd.cut(
        out["Age"],
        bins=[0, 39, 59, 74, 200],
        labels=["<40", "40-59", "60-74", "75+"],
    )
    out["High_Prior_Visits"] = (out["Prior_Visits"] >= 3).astype(int)
    out["Long_LOS"] = (out["Length_of_Stay"] >= 7).astype(int)

    # Risk score (simple weighted index for reporting — not used as ML target)
    out["Composite_Risk_Score"] = (
        0.04 * (out["Age"] - 40).clip(lower=0)
        + 0.15 * out["Prior_Visits"]
        + 0.08 * out["Length_of_Stay"]
        + 0.5 * (out["Chronic_Condition"] == "Yes").astype(int)
        + 0.35 * out["Lab_Abnormal_Flag"]
    ).round(2)

    return out


def main() -> None:
    raw = load_raw()
    print(f"Loaded {len(raw):,} rows from {RAW_DATA_PATH}\n")
    report_quality(raw)

    clean = clean_dataframe(raw)
    CLEAN_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    clean.to_csv(CLEAN_DATA_PATH, index=False)

    print(f"\n=== Saved cleaned data: {CLEAN_DATA_PATH} ({len(clean):,} rows) ===")
    print("Readmission rate after cleaning:", clean["Readmitted_30_Days"].mean().round(4))


if __name__ == "__main__":
    main()
