"""
Central paths for the Hospital Readmission Risk Analysis project.
"""
from pathlib import Path

# Project root (parent of scripts/)
ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"
RAW_DATA_PATH = DATA_DIR / "raw_readmissions.csv"
CLEAN_DATA_PATH = DATA_DIR / "clean_readmissions.csv"
SQLITE_DB_PATH = DATA_DIR / "readmissions.db"

REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
SQL_DIR = ROOT / "sql"
