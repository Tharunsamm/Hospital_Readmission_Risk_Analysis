"""
Train and compare Logistic Regression vs Decision Tree for 30-day readmission.

Outputs:
- Printed classification metrics and confusion matrices
- reports/figures/feature_importance.png (Decision Tree)
- reports/figures/logistic_coefficients.png (Logistic Regression |coef|)
- reports/figures/confusion_matrices.png

Usage:
    python scripts/ml_models.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.config import CLEAN_DATA_PATH, FIGURES_DIR  # noqa: E402


FEATURE_COLS = [
    "Age",
    "Gender",
    "Diagnosis_Category",
    "Length_of_Stay",
    "Prior_Visits",
    "Discharge_Disposition",
    "Insurance_Type",
    "Number_of_Medications",
    "Chronic_Condition",
    "Lab_Abnormal_Flag",
]

NUMERIC_FEATURES = [
    "Age",
    "Length_of_Stay",
    "Prior_Visits",
    "Number_of_Medications",
    "Lab_Abnormal_Flag",
]
CATEGORICAL_FEATURES = [
    "Gender",
    "Diagnosis_Category",
    "Discharge_Disposition",
    "Insurance_Type",
    "Chronic_Condition",
]


def load_data() -> pd.DataFrame:
    if not CLEAN_DATA_PATH.exists():
        raise FileNotFoundError(f"Missing {CLEAN_DATA_PATH}. Run data_cleaning.py first.")
    return pd.read_csv(CLEAN_DATA_PATH)


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )


def evaluate_model(name: str, model, X_test, y_test) -> dict:
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    cm = confusion_matrix(y_test, y_pred)

    print(f"\n===== {name} =====")
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall:    {rec:.4f}")
    print(f"F1-score:  {f1:.4f}")
    print("Confusion matrix [[TN, FP],[FN, TP]]:")
    print(cm)
    print("\nClassification report:")
    print(classification_report(y_test, y_pred, digits=4, zero_division=0))

    return {
        "name": name,
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "y_pred": y_pred,
        "cm": cm,
    }


def plot_confusion_matrices(y_test, y_pred_log, y_pred_tree) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    ConfusionMatrixDisplay.from_predictions(y_test, y_pred_log, ax=axes[0], colorbar=False)
    axes[0].set_title("Logistic Regression")
    ConfusionMatrixDisplay.from_predictions(y_test, y_pred_tree, ax=axes[1], colorbar=False)
    axes[1].set_title("Decision Tree")
    plt.suptitle("30-Day Readmission — Test Set Confusion Matrices", y=1.02)
    plt.tight_layout()
    path = FIGURES_DIR / "confusion_matrices.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\nSaved confusion matrices: {path}")


def plot_bar_importance(feature_names: list[str], values: np.ndarray, title: str, outfile: Path) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    idx = np.argsort(values)[::-1][:20]
    plt.figure(figsize=(9, 6))
    plt.barh(range(len(idx)), values[idx][::-1])
    plt.yticks(range(len(idx)), [feature_names[i] for i in idx][::-1])
    plt.xlabel("Importance")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(outfile, dpi=150)
    plt.close()
    print(f"Saved chart: {outfile}")


def train_models(df: pd.DataFrame, random_state: int = 42) -> None:
    X = df[FEATURE_COLS].copy()
    y = df["Readmitted_30_Days"].astype(int)
    X["Chronic_Condition"] = X["Chronic_Condition"].astype(str)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=random_state, stratify=y
    )

    log_reg = Pipeline(
        steps=[
            ("prep", build_preprocessor()),
            (
                "model",
                LogisticRegression(max_iter=2000, class_weight="balanced", random_state=random_state),
            ),
        ]
    )

    tree = Pipeline(
        steps=[
            ("prep", build_preprocessor()),
            (
                "model",
                DecisionTreeClassifier(
                    max_depth=6,
                    min_samples_leaf=50,
                    class_weight="balanced",
                    random_state=random_state,
                ),
            ),
        ]
    )

    log_reg.fit(X_train, y_train)
    tree.fit(X_train, y_train)

    pre_fit = build_preprocessor()
    pre_fit.fit(X_train)
    feature_names = list(pre_fit.get_feature_names_out())

    tree_model = tree.named_steps["model"]
    plot_bar_importance(
        feature_names,
        tree_model.feature_importances_,
        "Top Feature Importances — Decision Tree",
        FIGURES_DIR / "feature_importance.png",
    )

    log_model = log_reg.named_steps["model"]
    coef = np.ravel(log_model.coef_)
    plot_bar_importance(
        feature_names,
        np.abs(coef),
        "Top Features by |Coefficient| — Logistic Regression",
        FIGURES_DIR / "logistic_coefficients.png",
    )

    r_log = evaluate_model("Logistic Regression", log_reg, X_test, y_test)
    r_tree = evaluate_model("Decision Tree", tree, X_test, y_test)
    plot_confusion_matrices(y_test, r_log["y_pred"], r_tree["y_pred"])

    print("\n===== Which model performs better (and why)? =====")
    print(
        "Healthcare readmission is often an imbalanced problem: accuracy alone can hide\n"
        "poor detection of readmitted patients. Prefer F1 (balance of precision/recall)\n"
        "and inspect recall if catching true readmissions is the priority.\n"
    )
    if r_tree["f1"] > r_log["f1"]:
        print(
            f"Here, the Decision Tree achieved higher F1 ({r_tree['f1']:.4f} vs {r_log['f1']:.4f}). "
            "Tree models can capture non-linear interactions (for example, long LOS combined "
            "with many prior visits) without manual feature engineering."
        )
    elif r_log["f1"] > r_tree["f1"]:
        print(
            f"Here, Logistic Regression achieved higher F1 ({r_log['f1']:.4f} vs {r_tree['f1']:.4f}). "
            "A linear model can generalize well when risk increases smoothly with numeric factors, "
            "and it is often easier to explain to clinical stakeholders."
        )
    else:
        print("Both models achieved similar F1 on this test split; try cross-validation for a stabler comparison.")


def main() -> None:
    df = load_data()
    train_models(df)


if __name__ == "__main__":
    main()
