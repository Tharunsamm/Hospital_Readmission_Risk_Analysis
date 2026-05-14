"""
End-to-end pipeline for the portfolio project.

Recommended order:
1) Generate synthetic raw data
2) Clean and save CSV
3) EDA + charts
4) SQL analysis (SQLite)
5) Machine learning models

Usage:
    python scripts/run_pipeline.py
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run_step(description: str, script: str) -> None:
    print("\n" + "=" * 72)
    print(description)
    print("=" * 72)
    script_path = ROOT / script
    subprocess.check_call([sys.executable, str(script_path)], cwd=str(ROOT))


def main() -> None:
    run_step("Step 1/5 — Generate synthetic dataset", "scripts/generate_synthetic_data.py")
    run_step("Step 2/5 — Clean dataset", "scripts/data_cleaning.py")
    run_step("Step 3/5 — EDA + visualizations", "scripts/eda_and_visualizations.py")
    run_step("Step 4/5 — SQL analysis (SQLite)", "scripts/run_sql_analysis.py")
    run_step("Step 5/5 — Train ML models", "scripts/ml_models.py")
    print("\nAll steps completed successfully.")


if __name__ == "__main__":
    main()
