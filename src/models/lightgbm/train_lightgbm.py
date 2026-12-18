
import pandas as pd
import joblib

from pathlib import Path

from lightgbm import LGBMClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from src.preprocessing.split_data import split_data
from src.preprocessing.preprocess import build_preprocessor


# --------------------------------------------------
# PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "default of credit card clients.xls"
)

MODEL_PATH = PROJECT_ROOT / "models" / "lightgbm_baseline.joblib"


def main():
    TARGET = "default payment next month"
    df = pd.read_excel(DATA_PATH, header=1)
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)
    lightgbm_model = Pipeline([
        ("preprocessing", build_preprocessor("tree", "original")),

        ("classifier", LGBMClassifier(
            objective="binary",
            metric="binary_logloss",

            n_estimators=300,
            learning_rate=0.05,
            num_leaves=15,
            max_depth=-1,
            min_child_samples=20,

            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,

            reg_lambda=1,
            reg_alpha=0,

            random_state=42,
            n_jobs=-1,
            verbose=-1
        ))
    ])
    print("\nTraining LightGBM model...")
    lightgbm_model.fit(X_train, y_train)
    def evaluate_model(model, X, y, dataset_name):

        probabilities = model.predict_proba(X)[:, 1]

        predictions = (probabilities >= 0.5).astype(int)

        accuracy = accuracy_score(y, predictions)
        roc_auc = roc_auc_score(y, probabilities)
        pr_auc = average_precision_score(y, probabilities)

        precision = precision_score(
            y, predictions, zero_division=0
        )

        recall = recall_score(
            y, predictions, zero_division=0
        )

        f1 = f1_score(
            y, predictions, zero_division=0
        )

        tn, fp, fn, tp = confusion_matrix(
            y, predictions, labels=[0, 1]
        ).ravel()

        print("\n" + "=" * 60)
        print(f"{dataset_name} PERFORMANCE")
        print("=" * 60)

        print(f"Accuracy  : {accuracy:.4f}")
        print(f"ROC-AUC   : {roc_auc:.4f}")
        print(f"PR-AUC    : {pr_auc:.4f}")
        print(f"Precision : {precision:.4f}")
        print(f"Recall    : {recall:.4f}")
        print(f"F1-score  : {f1:.4f}")

        print("\nConfusion Matrix:")
        print(f"TN: {tn} | FP: {fp}")
        print(f"FN: {fn} | TP: {tp}")
    evaluate_model(
        lightgbm_model,
        X_train,
        y_train,
        "TRAINING"
    )
    evaluate_model(
        lightgbm_model,
        X_val,
        y_val,
        "VALIDATION"
    )
    MODEL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )
    joblib.dump(lightgbm_model, MODEL_PATH)
    print("\nLightGBM model saved successfully.")
    print(f"Saved at: {MODEL_PATH}")


if __name__ == "__main__":
    main()
