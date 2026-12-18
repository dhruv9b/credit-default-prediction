import pandas as pd
import joblib

from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score
)

from src.preprocessing.split_data import split_data
from src.preprocessing.preprocess import build_preprocessor


def main():
    df = pd.read_excel(
        "data/raw/default of credit card clients.xls",
        header=1
    )
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)
    models = {}
    logistic_model = Pipeline([
        ("preprocessing", build_preprocessor("linear", "original")),
        ("classifier", LogisticRegression(
            max_iter=1000,
            random_state=42
        ))
    ])
    logistic_model.fit(X_train, y_train)
    models["Logistic Regression"] = logistic_model
    models["Tuned Decision Tree"] = joblib.load(
        "models/best_decision_tree.joblib"
    )
    models["Baseline Random Forest"] = joblib.load(
        "models/random_forest_baseline.joblib"
    )
    models["Tuned Random Forest"] = joblib.load(
        "models/best_random_forest.joblib"
    )
    def evaluate_model(model, X, y, model_name, dataset_name):

        probabilities = model.predict_proba(X)[:, 1]

        predictions = (probabilities >= 0.5).astype(int)

        return {
            "model": model_name,
            "dataset": dataset_name,
            "accuracy": accuracy_score(y, predictions),
            "roc_auc": roc_auc_score(y, probabilities),
            "pr_auc": average_precision_score(y, probabilities),
            "precision": precision_score(y, predictions, zero_division=0),
            "recall": recall_score(y, predictions, zero_division=0),
            "f1": f1_score(y, predictions, zero_division=0)
        }
    results = []
    for model_name, model in models.items():

        results.append(
            evaluate_model(
                model, X_train, y_train,
                model_name, "Training"
            )
        )

        results.append(
            evaluate_model(
                model, X_val, y_val,
                model_name, "Validation"
            )
        )
    results_df = pd.DataFrame(results)
    metrics = [
        "accuracy",
        "roc_auc",
        "pr_auc",
        "precision",
        "recall",
        "f1"
    ]
    for dataset in ["Training", "Validation"]:

        print(f"\n{dataset.upper()} MODEL COMPARISON")
        print("=" * 100)

        subset = results_df[
            results_df["dataset"] == dataset
        ]

        print(
            subset[
                ["model"] + metrics
            ].round(4).to_string(index=False)
        )
    Path("results").mkdir(exist_ok=True)
    results_df.to_csv(
        "results/model_comparison.csv",
        index=False
    )
    print("\nResults saved to results/model_comparison.csv")


if __name__ == "__main__":
    main()
