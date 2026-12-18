"""
Experiment: credit-utilization feature engineering (Stage 8, Exp 2).

Compares:
  - original_29 : saved regularized models (original 29-feature pipelines)
  - repayment_34: Experiment 1 models (29 + 5 repayment features)
  - engineered_43: newly trained models (29 + 5 repayment + 9 utilization)

Same train/validation split, same labels, classifier hyperparameters
copied from the saved original models via get_params().
No test set usage, no hyperparameter tuning.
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
# PATHS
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
        "repayment": "models/xgboost_repayment_features.joblib",
        "engineered": "models/xgboost_utilization_features.joblib",
        "classifier": XGBClassifier,
    },
    "CatBoost": {
        "original": "models/best_catboost_regularized.joblib",
        "repayment": "models/catboost_repayment_features.joblib",
        "engineered": "models/catboost_utilization_features.joblib",
        "classifier": CatBoostClassifier,
    },
}

RESULTS_PATH = (
    PROJECT_ROOT
    / "results"
    / "utilization_feature_experiment.csv"
)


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
    def evaluate(model, X_train, X_val, y_train, y_val):
        train_m = proba_metrics(model, X_train, y_train)
        val_m = proba_metrics(model, X_val, y_val)

        row = {
            "train_roc_auc": train_m["roc_auc"],
            "val_roc_auc": val_m["roc_auc"],
            "train_pr_auc": train_m["pr_auc"],
            "val_pr_auc": val_m["pr_auc"],
        }
        for t in (0.5, 0.30, 0.25):
            m = threshold_metrics(y_val, val_m["proba"], t)
            row[f"val_precision@{t:.2f}"] = m["precision"]
            row[f"val_recall@{t:.2f}"] = m["recall"]
            row[f"val_f1@{t:.2f}"] = m["f1"]
        return row
    df = pd.read_excel(DATA_PATH, header=1)
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)
    rows = []
    for name, cfg in MODELS.items():

        # ---- ORIGINAL (saved 29-feature pipeline) ----
        original_model = joblib.load(PROJECT_ROOT / cfg["original"])
        rows.append({
            "model": name,
            "features": "original_29",
            **evaluate(original_model, X_train, X_val, y_train, y_val),
        })

        # ---- REPAYMENT (Experiment 1, saved 34-feature pipeline) ----
        repayment_model = joblib.load(PROJECT_ROOT / cfg["repayment"])
        rows.append({
            "model": name,
            "features": "repayment_34",
            **evaluate(repayment_model, X_train, X_val, y_train, y_val),
        })

        # ---- ENGINEERED (new 43-feature pipeline,
        #      identical classifier hyperparameters) ----
        clf_params = (
            original_model
            .named_steps["classifier"]
            .get_params()
        )

        engineered_model = Pipeline([
            ("preprocessing", build_preprocessor("tree", "combined")),
            ("classifier", cfg["classifier"](**clf_params))
        ])

        print(f"\nTraining {name} with utilization features...")
        engineered_model.fit(X_train, y_train)

        rows.append({
            "model": name,
            "features": "engineered_43",
            **evaluate(engineered_model, X_train, X_val, y_train, y_val),
        })

        out_path = PROJECT_ROOT / cfg["engineered"]
        joblib.dump(engineered_model, out_path)
        print(f"Saved: {out_path}")
    results = pd.DataFrame(rows)
    metric_cols = [
        "train_roc_auc", "val_roc_auc",
        "train_pr_auc", "val_pr_auc",
        "val_precision@0.50", "val_recall@0.50", "val_f1@0.50",
        "val_precision@0.30", "val_recall@0.30", "val_f1@0.30",
        "val_precision@0.25", "val_recall@0.25", "val_f1@0.25",
    ]
    def diff_row(model_name, base_features):
        base = results[
            (results["model"] == model_name)
            & (results["features"] == base_features)
        ].iloc[0]
        eng = results[
            (results["model"] == model_name)
            & (results["features"] == "engineered_43")
        ].iloc[0]
        row = {
            "model": model_name,
            "features": f"diff ({base_features} -> engineered_43)",
        }
        for col in metric_cols:
            row[col] = round(eng[col] - base[col], 4)
        return row
    diff_rows = pd.DataFrame(columns=["model", "features"] + metric_cols)
    for model_name in MODELS:
        for base in ("original_29", "repayment_34"):
            diff_rows = pd.concat(
                [diff_rows, pd.DataFrame([diff_row(model_name, base)])],
                ignore_index=True
            )
    pd.set_option("display.width", 260)
    pd.set_option("display.max_columns", 60)
    print("\n" + "=" * 130)
    print("UTILIZATION FEATURE EXPERIMENT")
    print("=" * 130)
    print(results.round(4).to_string(index=False))
    print("\n" + "=" * 130)
    print("DIFFERENCES")
    print("=" * 130)
    print(diff_rows.round(4).to_string(index=False))
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(RESULTS_PATH, index=False)
    diff_rows.to_csv(
        RESULTS_PATH.with_name("utilization_feature_experiment_diff.csv"),
        index=False
    )
    print(f"\nSaved: {RESULTS_PATH}")
    print(
        "Diff saved: "
        + str(RESULTS_PATH.with_name(
            "utilization_feature_experiment_diff.csv"))
    )


if __name__ == "__main__":
    main()
