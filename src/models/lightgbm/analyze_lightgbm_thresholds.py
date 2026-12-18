
import pandas as pd
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from src.preprocessing.split_data import split_data
from joblib import load


def main():
    DATA_PATH = "data/raw/default of credit card clients.xls"
    df = pd.read_excel(DATA_PATH, header=1)
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)
    model = load("models/best_lightgbm_regularized.joblib")
    y_val_proba = model.predict_proba(X_val)[:, 1]
    thresholds = [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]
    results = []
    for threshold in thresholds:

        y_val_pred = (y_val_proba >= threshold).astype(int)

        accuracy = accuracy_score(y_val, y_val_pred)
        precision = precision_score(y_val, y_val_pred, zero_division=0)
        recall = recall_score(y_val, y_val_pred, zero_division=0)
        f1 = f1_score(y_val, y_val_pred, zero_division=0)

        tn, fp, fn, tp = confusion_matrix(
            y_val, y_val_pred, labels=[0, 1]
        ).ravel()

        results.append({
            "threshold": threshold,
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "TN": tn,
            "FP": fp,
            "FN": fn,
            "TP": tp
        })
    results_df = pd.DataFrame(results)
    print("\n" + "=" * 100)
    print("LIGHTGBM THRESHOLD ANALYSIS")
    print("=" * 100)
    print(results_df.round(4).to_string(index=False))
    best_f1 = results_df.loc[results_df["f1"].idxmax()]
    best_recall = results_df.loc[results_df["recall"].idxmax()]
    print("\nBEST F1 THRESHOLD")
    print(best_f1)
    print("\nHIGHEST RECALL THRESHOLD")
    print(best_recall)
    results_df.to_csv(
        "results/lightgbm_threshold_results.csv",
        index=False
    )
    print("\nThreshold results saved successfully.")


if __name__ == "__main__":
    main()
