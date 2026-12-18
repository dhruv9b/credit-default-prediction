import pandas as pd
import joblib

from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.ensemble import GradientBoostingClassifier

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


def main():
    df = pd.read_excel(
        "data/raw/default of credit card clients.xls",
        header=1
    )
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)
    gradient_boosting_model = Pipeline([
        ("preprocessing", build_preprocessor("tree", "original")),

        ("classifier", GradientBoostingClassifier(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=3,
            min_samples_split=2,
            min_samples_leaf=1,
            subsample=1.0,
            random_state=42
        ))
    ])
    gradient_boosting_model.fit(X_train, y_train)
    def evaluate_model(model, X, y, dataset_name):

        probabilities = model.predict_proba(X)[:, 1]
        predictions = (probabilities >= 0.5).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y, predictions
        ).ravel()

        print(f"\n{dataset_name} PERFORMANCE")
        print("=" * 60)

        print(f"Accuracy  : {accuracy_score(y, predictions):.4f}")
        print(f"ROC-AUC   : {roc_auc_score(y, probabilities):.4f}")
        print(f"PR-AUC    : {average_precision_score(y, probabilities):.4f}")
        print(f"Precision : {precision_score(y, predictions, zero_division=0):.4f}")
        print(f"Recall    : {recall_score(y, predictions, zero_division=0):.4f}")
        print(f"F1-score  : {f1_score(y, predictions, zero_division=0):.4f}")

        print("\nConfusion Matrix:")
        print(f"TN: {tn} | FP: {fp}")
        print(f"FN: {fn} | TP: {tp}")
    evaluate_model(
        gradient_boosting_model,
        X_train,
        y_train,
        "TRAINING"
    )
    evaluate_model(
        gradient_boosting_model,
        X_val,
        y_val,
        "VALIDATION"
    )
    Path("models").mkdir(exist_ok=True)
    joblib.dump(
        gradient_boosting_model,
        "models/gradient_boosting_baseline.joblib"
    )
    print("\nGradient Boosting model saved successfully.")


if __name__ == "__main__":
    main()
