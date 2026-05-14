# Hospital Readmission Risk Analysis

End-to-end healthcare analytics portfolio project: **explore patient factors associated with 30-day hospital readmission** and train **baseline machine learning models** to predict readmission likelihood.

## Overview

This repository contains a complete workflow:

1. **Dataset**: synthetic readmission-style patient records (HIPAA-safe default) with an optional real public dataset pointer.
2. **Cleaning**: reproducible Python cleaning pipeline.
3. **EDA + charts**: Pandas summaries and Matplotlib/Seaborn figures saved to `reports/figures/`.
4. **SQL analytics**: queries executed against SQLite after loading the cleaned CSV.
5. **Modeling**: Logistic Regression vs Decision Tree with standard classification metrics.

## Business problem

Unplanned **30-day readmissions** are costly for health systems and stressful for patients. Hospitals want to identify patients who may benefit from additional discharge planning, follow-up, and transitional care. This project demonstrates how analytics and supervised learning can **surface risk patterns** and **prioritize outreach cohorts** (portfolio framing — not clinical deployment).

## Tools used

Python, Pandas, NumPy, SQL (SQLite), Matplotlib, Seaborn, Scikit-learn, Jupyter.

## Dataset description

### Default (synthetic)

Run:

```bash
python scripts/generate_synthetic_data.py
```

This creates `data/raw_readmissions.csv` with columns such as:

- `Patient_ID`, `Age`, `Gender`
- `Diagnosis_Code`, `Diagnosis_Category`
- `Length_of_Stay`, `Prior_Visits`
- `Discharge_Disposition`, `Insurance_Type`
- `Number_of_Medications`
- `Chronic_Condition`, `Lab_Abnormal_Flag`
- `Readmitted_30_Days` (0/1)

### Optional real public dataset (UCI / CMS-style research extract)

A commonly used public research dataset for readmission modeling is the **Diabetes 130-US hospitals** dataset (de-identified). It is not identical to the schema above, but it is realistic for learning and benchmarking.

- [UCI Machine Learning Repository — Diabetes 130-US hospitals for years 1999–2008](https://archive.ics.uci.edu/ml/datasets/Diabetes+130-US+hospitals++for+years+1999-2008+)

Typical download steps:

1. Open the UCI page and download the dataset files (follow the site’s current download UI).
2. Place the CSV in `data/` (for example `data/diabetic_data.csv`).
3. Create a small adapter notebook/script to rename/map columns to this project’s schema if you want to reuse the same pipelines.

> Note: public datasets can still have usage constraints; read the dataset documentation on UCI before publishing derived work.

## Key questions answered

- What is the **overall 30-day readmission rate**?
- How does readmission vary by **age group**, **diagnosis category**, and **insurance type**?
- How are **length of stay** and **prior visits** related to readmission?
- Which **baseline ML model** performs better on precision/recall/F1 for this dataset?

## Project workflow

```text
data/raw_readmissions.csv   # generated
        ↓
scripts/data_cleaning.py → data/clean_readmissions.csv
        ↓
scripts/eda_and_visualizations.py → reports/figures/*.png
        ↓
scripts/run_sql_analysis.py → data/readmissions.db + printed SQL results
        ↓
scripts/ml_models.py → metrics + reports/figures/*model charts*
```

Run everything:

```bash
python scripts/run_pipeline.py
```

## Key insights (representative)

Insights depend on the synthetic seed, but the generator encodes realistic tendencies:

- Higher readmission rates for patients with **more prior utilization** and **longer stays**.
- **Chronic conditions** and **abnormal labs** generally increase readmission prevalence.
- **Diagnosis category** differences help segment risk for operational reporting.

See `reports/FINAL_REPORT.md` for a narrative write-up you can adapt after you run the pipeline locally.

## Model results

Run:

```bash
python scripts/ml_models.py
```

You will get train/test evaluation for **Logistic Regression** and **Decision Tree**, including **accuracy, precision, recall, F1**, and **confusion matrices**, plus:

- `reports/figures/feature_importance.png` (tree-based importances)
- `reports/figures/logistic_coefficients.png` (magnitude of logistic coefficients on transformed features)
- `reports/figures/confusion_matrices.png`

**Which model is better?** Prefer **F1** (and clinically motivated tradeoffs between precision/recall) over accuracy alone, especially when readmissions are a minority class. Trees can capture non-linear thresholds; logistic regression is often a strong, explainable baseline.

## How to run the project

### 1) Create a virtual environment (recommended)

```bash
python -m venv .venv
```

Activate:

- Windows (PowerShell): `.venv\Scripts\Activate.ps1`
- macOS/Linux: `source .venv/bin/activate`

### 2) Install dependencies

```bash
pip install -r requirements.txt
```

### 3) Run the pipeline

```bash
python scripts/run_pipeline.py
```

### 4) Optional: Jupyter

```bash
jupyter lab
```

Open `notebooks/01_eda_and_visualizations.ipynb`.

## Resume bullet points

- Analyzed patient readmission data using Python, SQL, and Pandas to identify high-risk patient segments based on diagnosis codes, length of stay, and prior visit history.
- Applied exploratory data analysis and statistical correlation techniques to uncover key factors contributing to 30-day hospital readmissions across patient demographics.
- Built logistic regression and decision tree models using Scikit-learn to predict readmission likelihood and support early intervention strategies.

## Repository structure

```text
data/                  # generated CSV + SQLite DB
notebooks/             # interactive EDA
sql/                   # SQL analysis queries
scripts/               # generation, cleaning, EDA, SQL runner, ML, pipeline
reports/               # final report + figures
README.md
requirements.txt
```

## License / disclaimer

This project is for **education and portfolio** purposes. It is **not** medical advice and is **not** intended for clinical decision-making without rigorous validation, governance, and compliance review.
