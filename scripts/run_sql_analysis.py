"""
Run SQL analytics against the cleaned dataset using SQLite.

This script:
1. Creates (or overwrites) a SQLite database under data/
2. Loads clean_readmissions.csv into a `patients` table
3. Executes each query block in sql/readmission_analysis.sql and prints results

Usage:
    python scripts/run_sql_analysis.py
"""
from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.config import CLEAN_DATA_PATH, SQLITE_DB_PATH, SQL_DIR  # noqa: E402


def load_sql_file(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def split_sql_statements(sql_text: str) -> list[str]:
    """Split on semicolons, skipping comments-only chunks."""
    parts: list[str] = []
    buf: list[str] = []
    for line in sql_text.splitlines():
        stripped = line.strip()
        if stripped.startswith("--") or stripped == "":
            continue
        buf.append(line)
        if stripped.endswith(";"):
            stmt = "\n".join(buf).strip()
            if stmt:
                parts.append(stmt)
            buf = []
    return parts


def main() -> None:
    if not CLEAN_DATA_PATH.exists():
        raise FileNotFoundError(f"Missing {CLEAN_DATA_PATH}. Run data_cleaning.py first.")

    sql_path = SQL_DIR / "readmission_analysis.sql"
    if not sql_path.exists():
        raise FileNotFoundError(f"Missing {sql_path}")

    df = pd.read_csv(CLEAN_DATA_PATH)
    SQLITE_DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    con = sqlite3.connect(SQLITE_DB_PATH)
    try:
        df.to_sql("patients", con, if_exists="replace", index=False)
        print(f"Loaded {len(df):,} rows into SQLite table 'patients' ({SQLITE_DB_PATH})\n")

        stmts = split_sql_statements(load_sql_file(sql_path))
        for i, stmt in enumerate(stmts, start=1):
            print("=" * 72)
            print(f"Query {i}")
            print(stmt)
            print("-" * 72)
            out = pd.read_sql_query(stmt, con)
            # Show full result for small outputs; truncate wide tables in console
            with pd.option_context("display.max_rows", 20, "display.width", 120):
                print(out.to_string(index=False))
            print()
    finally:
        con.close()


if __name__ == "__main__":
    main()
