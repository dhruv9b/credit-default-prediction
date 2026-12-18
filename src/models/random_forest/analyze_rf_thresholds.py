
import pandas as pd
import joblib

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from src.preprocessing.split_data import split_data


def main():
    df = pd.read_excel(
        "data/raw/default of credit card clients.xls",
        header=1
    )
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)
    model = joblib.load("models/best_random_forest.joblib")
    y_val_prob = model.predict_proba(X_val)[:, 1]
    thresholds = [0.20, 0.25, 0.30, 0.35, 0.40,
                  0.45, 0.50, 0.55, 0.60]
    results = []
    for threshold in thresholds:

        y_pred = (y_val_prob >= threshold).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_val, y_pred
        ).ravel()

        results.append({
            "threshold": threshold,
            "accuracy": accuracy_score(y_val, y_pred),
            "precision": precision_score(y_val, y_pred, zero_division=0),
            "recall": recall_score(y_val, y_pred, zero_division=0),
            "f1": f1_score(y_val, y_pred, zero_division=0),
            "TN": tn,
            "FP": fp,
            "FN": fn,
            "TP": tp
        })
    results_df = pd.DataFrame(results)
    print("\nRANDOM FOREST THRESHOLD ANALYSIS")
    print("=" * 110)
    print(results_df.to_string(index=False))
    results_df.to_csv(
        "results/random_forest_threshold_results.csv",
        index=False
    )
    print("\nResults saved successfully.")


if __name__ == "__main__":
    main()
