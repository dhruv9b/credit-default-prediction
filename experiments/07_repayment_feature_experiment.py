"""
Experiment: repayment-behaviour feature engineering (Stage 8, Exp 1).

Compares the saved regularized XGBoost / CatBoost models (original
29-feature pipelines) against newly trained models using the updated
34-feature pipelines that add five repayment-behaviour features.

- Same train/validation split, same labels.
- Same classifier hyperparameters (read from the saved models).
- Test set is not used. No hyperparameter tuning, no threshold search.
"""

import sys

import pandas as pd
import joblib

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from xgboost import XGBClassifier
from catboost import CatBoostClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score
)

from src.preprocessing.split_data import split_data
from src.preprocessing.preprocess import build_preprocessor


# --------------------------------------------------
# PATHS (PROJECT_ROOT defined above)
# --------------------------------------------------

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "default of credit card clients.xls"
)

MODELS = {
    "XGBoost": {
        "original": "models/best_xgboost_regularized.joblib",
        "engineered": "models/xgboost_repayment_features.joblib",
        "classifier": XGBClassifier,
    },
    "CatBoost": {
        "original": "models/best_catboost_regularized.joblib",
        "engineered": "models/catboost_repayment_features.joblib",
        "classifier": CatBoostClassifier,
    },
}

RESULTS_PATH = (
    PROJECT_ROOT
    / "results"
    / "repayment_feature_experiment.csv"
)

TARGET = "default payment next month"


def main():
    def proba_metrics(model, X, y):
        proba = model.predict_proba(X)[:, 1]
        return {
            "roc_auc": roc_auc_score(y, proba),
            "pr_auc": average_precision_score(y, proba),
            "proba": proba,
        }
    def threshold_metrics(y, proba, threshold):
        pred = (proba >= threshold).astype(int)
        return {
            "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred, zero_division=0),
            "f1": f1_score(y, pred, zero_division=0),
        }
    df = pd.read_excel(DATA_PATH, header=1)
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)
    rows = []
    for name, cfg in MODELS.items():

        # ---- ORIGINAL MODEL (saved 29-feature pipeline) ----
        original_model = joblib.load(PROJECT_ROOT / cfg["original"])

        train_m = proba_metrics(original_model, X_train, y_train)
        val_m = proba_metrics(original_model, X_val, y_val)

        t05 = threshold_metrics(y_val, val_m["proba"], 0.5)
        t03 = threshold_metrics(y_val, val_m["proba"], 0.30)
        t025 = threshold_metrics(y_val, val_m["proba"], 0.25)

        rows.append({
            "model": name,
            "features": "original_29",
            "train_roc_auc": train_m["roc_auc"],
            "val_roc_auc": val_m["roc_auc"],
            "train_pr_auc": train_m["pr_auc"],
            "val_pr_auc": val_m["pr_auc"],
            "val_precision@0.5": t05["precision"],
            "val_recall@0.5": t05["recall"],
            "val_f1@0.5": t05["f1"],
            "val_f1@0.30": t03["f1"],
            "val_f1@0.25": t025["f1"],
        })

        # ---- NEW MODEL (updated 34-feature pipeline,
        #      identical classifier hyperparameters) ----
        clf_params = (
            original_model
            .named_steps["classifier"]
            .get_params()
        )

        engineered_model = Pipeline([
            ("preprocessing", build_preprocessor("tree", "repayment")),
            ("classifier", cfg["classifier"](**clf_params))
        ])

        print(f"\nTraining {name} with repayment features "
              f"({len(X_train.columns) + 5} input columns)...")

        engineered_model.fit(X_train, y_train)

        train_m = proba_metrics(engineered_model, X_train, y_train)
        val_m = proba_metrics(engineered_model, X_val, y_val)

        t05 = threshold_metrics(y_val, val_m["proba"], 0.5)
        t03 = threshold_metrics(y_val, val_m["proba"], 0.30)
        t025 = threshold_metrics(y_val, val_m["proba"], 0.25)

        rows.append({
            "model": name,
            "features": "engineered_34",
            "train_roc_auc": train_m["roc_auc"],
            "val_roc_auc": val_m["roc_auc"],
            "train_pr_auc": train_m["pr_auc"],
            "val_pr_auc": val_m["pr_auc"],
            "val_precision@0.5": t05["precision"],
            "val_recall@0.5": t05["recall"],
            "val_f1@0.5": t05["f1"],
            "val_f1@0.30": t03["f1"],
            "val_f1@0.25": t025["f1"],
        })

        # save under a separate filename
        out_path = PROJECT_ROOT / cfg["engineered"]
        joblib.dump(engineered_model, out_path)
        print(f"Saved: {out_path}")
    results = pd.DataFrame(rows)
    metric_cols = [
        "train_roc_auc", "val_roc_auc",
        "train_pr_auc", "val_pr_auc",
        "val_precision@0.5", "val_recall@0.5", "val_f1@0.5",
        "val_f1@0.30", "val_f1@0.25",
    ]
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 50)
    print("\n" + "=" * 120)
    print("REPAYMENT FEATURE EXPERIMENT")
    print("=" * 120)
    print(results.round(4).to_string(index=False))
    print("\n" + "=" * 120)
    print("DIFFERENCES (engineered_34 - original_29)")
    print("=" * 120)
    diff_rows = pd.DataFrame(columns=["model", "features"] + metric_cols)
    for model_name in MODELS:
        orig = results[
            (results["model"] == model_name)
            & (results["features"] == "original_29")
        ].iloc[0]
        eng = results[
            (results["model"] == model_name)
            & (results["features"] == "engineered_34")
        ].iloc[0]
        row = {"model": model_name, "features": "diff (engineered - original)"}
        for col in metric_cols:
            row[col] = round(eng[col] - orig[col], 4)
        diff_rows = pd.concat(
            [diff_rows, pd.DataFrame([row])], ignore_index=True
        )
    print(diff_rows.round(4).to_string(index=False))
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(RESULTS_PATH, index=False)
    diff_rows.to_csv(
        RESULTS_PATH.with_name("repayment_feature_experiment_diff.csv"),
        index=False
    )
    print(f"\nSaved: {RESULTS_PATH}")


if __name__ == "__main__":
    main()
