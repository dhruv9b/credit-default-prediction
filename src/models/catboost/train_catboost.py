
import pandas as pd
import joblib

from pathlib import Path

from catboost import CatBoostClassifier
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

MODEL_PATH = PROJECT_ROOT / "models" / "catboost_baseline.joblib"


def main():
    TARGET = "default payment next month"
    df = pd.read_excel(DATA_PATH, header=1)
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)
    catboost_model = Pipeline([
        ("preprocessing", build_preprocessor("tree", "original")),

        ("classifier", CatBoostClassifier(
            loss_function="Logloss",
            eval_metric="AUC",

            iterations=300,
            learning_rate=0.05,
            depth=6,
            l2_leaf_reg=3,
            random_strength=1,
            border_count=254,

            random_seed=42,
            thread_count=-1,
            verbose=False,
            allow_writing_files=False
        ))
    ])
    print("\nTraining CatBoost model...")
    catboost_model.fit(X_train, y_train)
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
        catboost_model,
        X_train,
        y_train,
        "TRAINING"
    )
    evaluate_model(
        catboost_model,
        X_val,
        y_val,
        "VALIDATION"
    )
    MODEL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )
    joblib.dump(catboost_model, MODEL_PATH)
    print("\nCatBoost model saved successfully.")
    print(f"Saved at: {MODEL_PATH}")


if __name__ == "__main__":
    main()
