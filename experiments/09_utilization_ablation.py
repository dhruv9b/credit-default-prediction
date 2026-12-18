"""
Ablation: credit-utilization features WITHOUT repayment engineered features.

Compares four configurations (all tree pipelines, XGBoost + CatBoost):
  - original_29   : saved regularized models (29 transformed features)
  - utilization_38: NEW - original 29 + 9 utilization features only
  - repayment_34  : Experiment 1 models (29 + 5 repayment)
  - engineered_43 : Experiment 2 models (29 + 5 repayment + 9 utilization)

Same split/labels, hyperparameters via get_params(), no tuning, no test set.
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
        "utilization_only": "models/xgboost_utilization_only.joblib",
        "classifier": XGBClassifier,
    },
    "CatBoost": {
        "original": "models/best_catboost_regularized.joblib",
        "repayment": "models/catboost_repayment_features.joblib",
        "engineered": "models/catboost_utilization_features.joblib",
        "utilization_only": "models/catboost_utilization_only.joblib",
        "classifier": CatBoostClassifier,
    },
}

RESULTS_PATH = (
    PROJECT_ROOT
    / "results"
    / "utilization_ablation_experiment.csv"
)


def main():
    utilization_only_preprocessor = build_preprocessor(
        "tree", "utilization"
    )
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

        original_model = joblib.load(PROJECT_ROOT / cfg["original"])

        # original_29
        rows.append({
            "model": name,
            "features": "original_29",
            **evaluate(original_model, X_train, X_val, y_train, y_val),
        })

        # repayment_34 (Exp 1, saved)
        repayment_model = joblib.load(PROJECT_ROOT / cfg["repayment"])
        rows.append({
            "model": name,
            "features": "repayment_34",
            **evaluate(repayment_model, X_train, X_val, y_train, y_val),
        })

        # engineered_43 (Exp 2, saved)
        engineered_model = joblib.load(PROJECT_ROOT / cfg["engineered"])
        rows.append({
            "model": name,
            "features": "engineered_43",
            **evaluate(engineered_model, X_train, X_val, y_train, y_val),
        })

        # utilization_38 (NEW: original 29 + 9 utilization only)
        clf_params = (
            original_model
            .named_steps["classifier"]
            .get_params()
        )

        util_model = Pipeline([
            ("preprocessing", utilization_only_preprocessor),
            ("classifier", cfg["classifier"](**clf_params))
        ])

        print(f"\nTraining {name} utilization-only (38 features)...")
        util_model.fit(X_train, y_train)

        rows.append({
            "model": name,
            "features": "utilization_38",
            **evaluate(util_model, X_train, X_val, y_train, y_val),
        })

        out_path = PROJECT_ROOT / cfg["utilization_only"]
        joblib.dump(util_model, out_path)
        print(f"Saved: {out_path}")
    results = pd.DataFrame(rows)
    metric_cols = [
        "train_roc_auc", "val_roc_auc",
        "train_pr_auc", "val_pr_auc",
        "val_precision@0.50", "val_recall@0.50", "val_f1@0.50",
        "val_precision@0.30", "val_recall@0.30", "val_f1@0.30",
        "val_precision@0.25", "val_recall@0.25", "val_f1@0.25",
    ]
    def make_diff(model_name, new_feat, base_feat):
        base = results[
            (results["model"] == model_name)
            & (results["features"] == base_feat)
        ].iloc[0]
        new = results[
            (results["model"] == model_name)
            & (results["features"] == new_feat)
        ].iloc[0]
        row = {
            "model": model_name,
            "comparison": f"{new_feat} vs {base_feat}",
        }
        for col in metric_cols:
            row[col] = round(new[col] - base[col], 4)
        return row
    diff_specs = [
        ("utilization_38", "original_29"),   # utilization alone
        ("engineered_43", "repayment_34"),   # utilization with repayment present
        ("engineered_43", "utilization_38"), # repayment with utilization present
    ]
    diff_rows = pd.DataFrame(
        columns=["model", "comparison"] + metric_cols
    )
    for model_name in MODELS:
        for new_feat, base_feat in diff_specs:
            diff_rows = pd.concat(
                [diff_rows, pd.DataFrame(
                    [make_diff(model_name, new_feat, base_feat)]
                )],
                ignore_index=True
            )
    pd.set_option("display.width", 260)
    pd.set_option("display.max_columns", 60)
    print("\n" + "=" * 130)
    print("UTILIZATION ABLATION EXPERIMENT")
    print("=" * 130)
    print(results.round(4).to_string(index=False))
    print("\n" + "=" * 130)
    print("DIFFERENCES")
    print("=" * 130)
    print(diff_rows.round(4).to_string(index=False))
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(RESULTS_PATH, index=False)
    diff_rows.to_csv(
        RESULTS_PATH.with_name("utilization_ablation_diff.csv"),
        index=False
    )
    print(f"\nSaved: {RESULTS_PATH}")


if __name__ == "__main__":
    main()
