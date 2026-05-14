"""
Exploratory data analysis and visualization for readmission project.

Saves figures to reports/figures/ for use in README and final report.

Usage:
    python scripts/eda_and_visualizations.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.config import CLEAN_DATA_PATH, FIGURES_DIR  # noqa: E402


def set_plot_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook", font_scale=1.05)
    plt.rcParams["figure.figsize"] = (8, 5)
    plt.rcParams["axes.titlesize"] = 13


def load_clean() -> pd.DataFrame:
    if not CLEAN_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Missing {CLEAN_DATA_PATH}. Run data_cleaning.py after generating raw data."
        )
    return pd.read_csv(CLEAN_DATA_PATH)


def print_eda_summary(df: pd.DataFrame) -> None:
    """Key EDA statistics requested for the portfolio narrative."""
    total = len(df)
    rate = df["Readmitted_30_Days"].mean()
    print("\n========== EDA SUMMARY ==========")
    print(f"Total patients (rows): {total:,}")
    print(f"Overall 30-day readmission rate: {rate:.2%}")

    print("\n--- Readmission rate by age group ---")
    by_age = df.groupby("Age_Group", observed=True)["Readmitted_30_Days"].agg(["mean", "count"])
    print(by_age.to_string())

    print("\n--- Readmission rate by diagnosis category ---")
    by_dx = (
        df.groupby("Diagnosis_Category")["Readmitted_30_Days"]
        .agg(["mean", "count"])
        .sort_values("mean", ascending=False)
    )
    print(by_dx.to_string())

    print("\n--- Length of stay vs readmission (mean LOS) ---")
    print(df.groupby("Readmitted_30_Days")["Length_of_Stay"].mean().to_string())

    print("\n--- Prior visits vs readmission (mean prior visits) ---")
    print(df.groupby("Readmitted_30_Days")["Prior_Visits"].mean().to_string())

    print("\n--- Chronic condition vs readmission rate ---")
    print(df.groupby("Chronic_Condition")["Readmitted_30_Days"].mean().to_string())

    print("\n--- Insurance type vs readmission rate ---")
    print(df.groupby("Insurance_Type")["Readmitted_30_Days"].mean().sort_values(ascending=False).to_string())


def save_all_figures(df: pd.DataFrame) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    set_plot_style()

    # 1) Readmission rate by diagnosis category
    plt.figure()
    order = (
        df.groupby("Diagnosis_Category")["Readmitted_30_Days"]
        .mean()
        .sort_values(ascending=False)
        .index
    )
    sns.barplot(data=df, x="Diagnosis_Category", y="Readmitted_30_Days", order=order, errorbar=("ci", 95))
    plt.ylabel("Readmission rate")
    plt.xlabel("Diagnosis category")
    plt.title("30-Day Readmission Rate by Diagnosis Category")
    plt.xticks(rotation=35, ha="right")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "readmission_by_diagnosis.png", dpi=150)
    plt.close()

    # 2) Readmission rate by age group
    plt.figure()
    age_order = ["<40", "40-59", "60-74", "75+"]
    sns.barplot(
        data=df,
        x="Age_Group",
        y="Readmitted_30_Days",
        order=age_order,
        errorbar=("ci", 95),
    )
    plt.ylabel("Readmission rate")
    plt.xlabel("Age group")
    plt.title("30-Day Readmission Rate by Age Group")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "readmission_by_age_group.png", dpi=150)
    plt.close()

    # 3) Length of stay distribution
    plt.figure()
    sns.histplot(data=df, x="Length_of_Stay", bins=30, kde=True, hue="Readmitted_30_Days", multiple="stack")
    plt.title("Length of Stay Distribution by Readmission Status")
    plt.xlabel("Length of stay (days)")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "los_distribution.png", dpi=150)
    plt.close()

    # 4) Prior visits vs readmission
    plt.figure()
    cap = int(df["Prior_Visits"].quantile(0.99))
    sub = df[df["Prior_Visits"] <= max(cap, 5)]
    sns.boxplot(data=sub, x="Readmitted_30_Days", y="Prior_Visits")
    plt.xlabel("Readmitted within 30 days (0 = No, 1 = Yes)")
    plt.ylabel("Prior visits (capped at high quantile for readability)")
    plt.title("Prior Visits vs 30-Day Readmission")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "prior_visits_vs_readmission.png", dpi=150)
    plt.close()

    # 5) Correlation heatmap (numeric + binary flags)
    num_df = df.select_dtypes(include=[np.number]).copy()
    # Drop Patient_ID from correlation matrix
    if "Patient_ID" in num_df.columns:
        num_df = num_df.drop(columns=["Patient_ID"])
    plt.figure(figsize=(10, 8))
    corr = num_df.corr(numeric_only=True)
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, square=False)
    plt.title("Correlation Heatmap (Numeric Features)")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "correlation_heatmap.png", dpi=150)
    plt.close()

    print(f"\nFigures saved under: {FIGURES_DIR}")


def main() -> None:
    df = load_clean()
    # Age_Group may load as string if CSV round-trip
    if df["Age_Group"].dtype.name == "object":
        df["Age_Group"] = pd.Categorical(df["Age_Group"], categories=["<40", "40-59", "60-74", "75+"], ordered=True)

    print_eda_summary(df)
    save_all_figures(df)


if __name__ == "__main__":
    main()
