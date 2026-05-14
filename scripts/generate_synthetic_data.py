"""
Generate a realistic synthetic hospital readmission dataset for portfolio use.

Synthetic data avoids HIPAA concerns while preserving plausible relationships
between clinical/administrative factors and 30-day readmission risk.

Usage (from project root):
    python scripts/generate_synthetic_data.py

Optional:
    python scripts/generate_synthetic_data.py --rows 10000 --seed 42
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

# Allow running as script from project root or scripts/
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.config import DATA_DIR, RAW_DATA_PATH  # noqa: E402


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate synthetic readmission CSV.")
    p.add_argument("--rows", type=int, default=8000, help="Number of patient rows.")
    p.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    p.add_argument(
        "--output",
        type=Path,
        default=RAW_DATA_PATH,
        help="Output CSV path (default: data/raw_readmissions.csv).",
    )
    return p.parse_args()


def generate_synthetic_readmissions(n_rows: int, seed: int) -> pd.DataFrame:
    """
    Build a dataframe with realistic distributions and a latent risk model
    for the binary outcome Readmitted_30_Days (0/1).
    """
    rng = np.random.default_rng(seed)

    patient_ids = np.arange(100_000, 100_000 + n_rows)

    age = rng.integers(25, 96, size=n_rows)
    # Slightly more missing noise in raw data (cleaning script will fix)
    age_noise = rng.random(n_rows)
    age = np.where(age_noise < 0.01, np.nan, age.astype(float))

    gender = rng.choice(["M", "F", "Other", "Unknown"], size=n_rows, p=[0.48, 0.48, 0.02, 0.02])

    diagnosis_categories = [
        "Cardiac",
        "Respiratory",
        "Diabetes",
        "Renal",
        "Infection",
        "GI",
        "Neurological",
        "Musculoskeletal",
        "Other",
    ]
    diagnosis_category = rng.choice(diagnosis_categories, size=n_rows, p=None)
    # Map category to fake ICD-10 style codes
    code_prefix = {
        "Cardiac": "I",
        "Respiratory": "J",
        "Diabetes": "E",
        "Renal": "N",
        "Infection": "A",
        "GI": "K",
        "Neurological": "G",
        "Musculoskeletal": "M",
        "Other": "Z",
    }
    diagnosis_code = [
        f"{code_prefix[c]}{rng.integers(10, 99)}.{rng.integers(0, 9)}"
        for c in diagnosis_category
    ]

    # Length of stay (days) — longer stays correlate with complexity
    length_of_stay = rng.poisson(lam=3.5, size=n_rows).astype(float)
    length_of_stay = np.clip(length_of_stay, 1, None)

    prior_visits = rng.poisson(lam=1.2, size=n_rows)

    discharge_disposition = rng.choice(
        ["Home", "Home with Home Health", "SNF", "Rehab", "AMA", "Other"],
        size=n_rows,
        p=[0.62, 0.15, 0.12, 0.06, 0.03, 0.02],
    )

    insurance_type = rng.choice(
        ["Medicare", "Medicaid", "Private", "Self-pay", "Unknown"],
        size=n_rows,
        p=[0.45, 0.15, 0.32, 0.05, 0.03],
    )

    number_of_medications = rng.integers(0, 21, size=n_rows)

    chronic_condition = rng.choice(["Yes", "No"], size=n_rows, p=[0.42, 0.58])
    lab_abnormal_flag = rng.choice([0, 1], size=n_rows, p=[0.55, 0.45])

    # Category-level risk offsets (log-odds)
    cat_risk = {
        "Cardiac": 0.35,
        "Respiratory": 0.25,
        "Diabetes": 0.2,
        "Renal": 0.45,
        "Infection": 0.15,
        "GI": 0.05,
        "Neurological": 0.1,
        "Musculoskeletal": -0.1,
        "Other": 0.0,
    }
    diag_effect = np.array([cat_risk[c] for c in diagnosis_category])

    chronic_num = (chronic_condition == "Yes").astype(float)
    age_filled = np.where(np.isnan(age), 65.0, age)

    # Latent logit model for readmission probability
    logit = (
        -2.6
        + 0.018 * (age_filled - 60)
        + 0.12 * prior_visits
        + 0.07 * length_of_stay
        + 0.9 * chronic_num
        + 0.55 * lab_abnormal_flag
        + 0.04 * (number_of_medications > 10).astype(float)
        + diag_effect
    )
    prob = 1 / (1 + np.exp(-logit))
    readmitted = rng.binomial(1, prob)

    df = pd.DataFrame(
        {
            "Patient_ID": patient_ids,
            "Age": age,
            "Gender": gender,
            "Diagnosis_Code": diagnosis_code,
            "Diagnosis_Category": diagnosis_category,
            "Length_of_Stay": length_of_stay,
            "Prior_Visits": prior_visits,
            "Discharge_Disposition": discharge_disposition,
            "Insurance_Type": insurance_type,
            "Number_of_Medications": number_of_medications,
            "Chronic_Condition": chronic_condition,
            "Lab_Abnormal_Flag": lab_abnormal_flag,
            "Readmitted_30_Days": readmitted,
        }
    )

    # Inject a few duplicate Patient_IDs and messy categories for cleaning demo
    dup_idx = rng.choice(n_rows, size=max(1, n_rows // 400), replace=False)
    prev_ids = df.loc[(dup_idx.astype(int) - 1) % n_rows, "Patient_ID"].values
    df.loc[dup_idx, "Patient_ID"] = prev_ids

    messy = rng.choice(n_rows, size=max(1, n_rows // 200), replace=False)
    df.loc[messy, "Gender"] = rng.choice(["m", "f", "MALE", "female"], size=len(messy))

    messy_ins = rng.choice(n_rows, size=max(1, n_rows // 300), replace=False)
    df.loc[messy_ins, "Insurance_Type"] = rng.choice(
        ["medicare", "MEDICAID", " private "], size=len(messy_ins)
    )

    return df


def main() -> None:
    args = _parse_args()
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    df = generate_synthetic_readmissions(args.rows, args.seed)
    df.to_csv(args.output, index=False)
    print(f"Wrote {len(df):,} rows to {args.output}")
    print("Overall readmission rate (raw):", df["Readmitted_30_Days"].mean().round(3))


if __name__ == "__main__":
    main()
