
import pandas as pd
import joblib

from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from src.preprocessing.split_data import split_data


def main():
    DATA_PATH = "data/raw/default of credit card clients.xls"
    df = pd.read_excel(DATA_PATH, header=1)
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)
    best_model = joblib.load(
        "models/best_decision_tree.joblib"
    )
    y_val_prob = best_model.predict_proba(X_val)[:, 1]
    thresholds = [
        0.2, 0.25, 0.3, 0.35, 0.4,
        0.45, 0.5, 0.55, 0.6
    ]
    results = []
    for threshold in thresholds:

        y_pred = (y_val_prob >= threshold).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_val,
            y_pred,
            labels=[0, 1]
        ).ravel()

        results.append({
            "threshold": threshold,
            "accuracy": accuracy_score(y_val, y_pred),
            "precision": precision_score(
                y_val, y_pred, zero_division=0
            ),
            "recall": recall_score(
                y_val, y_pred, zero_division=0
            ),
            "f1": f1_score(
                y_val, y_pred, zero_division=0
            ),
            "TN": tn,
            "FP": fp,
            "FN": fn,
            "TP": tp
        })
    results_df = pd.DataFrame(results)
    print("\n" + "=" * 80)
    print("DECISION TREE THRESHOLD ANALYSIS")
    print("=" * 80)
    print(results_df.round(4).to_string(index=False))
    results_df.to_csv(
        "results/decision_tree_threshold_results.csv",
        index=False
    )
    print("\nThreshold results saved.")


if __name__ == "__main__":
    main()
