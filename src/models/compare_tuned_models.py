
import pandas as pd

from joblib import load
from pathlib import Path

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score
)

from src.preprocessing.split_data import split_data


# --------------------------------------------------
# PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "default of credit card clients.xls"
)

MODELS = {
    "XGBoost": "models/best_xgboost_regularized.joblib",
    "LightGBM": "models/best_lightgbm_regularized.joblib",
    "CatBoost": "models/best_catboost_regularized.joblib",
}


def main():
    df = pd.read_excel(DATA_PATH, header=1)
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)
    THRESHOLDS = [i / 100 for i in range(5, 96, 5)]
    def best_f1_threshold(y_true, y_proba):
        best = None
        for t in THRESHOLDS:
            pred = (y_proba >= t).astype(int)
            f1 = f1_score(y_true, pred, zero_division=0)
            if best is None or f1 > best["f1"]:
                best = {
                    "threshold": t,
                    "f1": f1,
                    "precision": precision_score(y_true, pred, zero_division=0),
                    "recall": recall_score(y_true, pred, zero_division=0),
                }
        return best
    rows = []
    for name, path in MODELS.items():
        model = load(PROJECT_ROOT / path)

        train_proba = model.predict_proba(X_train)[:, 1]
        val_proba = model.predict_proba(X_val)[:, 1]

        train_pred = (train_proba >= 0.5).astype(int)
        val_pred = (val_proba >= 0.5).astype(int)

        best = best_f1_threshold(y_val, val_proba)

        rows.append({
            "Model": name,
            "Train ROC-AUC": roc_auc_score(y_train, train_proba),
            "Val ROC-AUC": roc_auc_score(y_val, val_proba),
            "Train PR-AUC": average_precision_score(y_train, train_proba),
            "Val PR-AUC": average_precision_score(y_val, val_proba),
            "Val Precision @0.5": precision_score(y_val, val_pred, zero_division=0),
            "Val Recall @0.5": recall_score(y_val, val_pred, zero_division=0),
            "Val F1 @0.5": f1_score(y_val, val_pred, zero_division=0),
            "Best Val F1": best["f1"],
            "Best F1 Threshold": best["threshold"],
            "Precision @BestF1": best["precision"],
            "Recall @BestF1": best["recall"],
        })

        print(f"{name} done.")
    comparison = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 50)
    print("\n" + "=" * 140)
    print("TUNED / REGULARIZED MODEL COMPARISON")
    print("=" * 140)
    print(comparison.round(4).to_string(index=False))
    RESULTS_PATH = PROJECT_ROOT / "results" / "tuned_model_comparison.csv"
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(RESULTS_PATH, index=False)
    print(f"\nComparison saved to: {RESULTS_PATH}")


if __name__ == "__main__":
    main()
