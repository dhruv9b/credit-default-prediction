import pandas as pd

from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)

from src.preprocessing.split_data import split_data
from src.models.logistic_regression.logistic_regression import logistic_model


def main():
    DATA_PATH = "data/raw/default of credit card clients.xls"
    df = pd.read_excel(DATA_PATH, header=1)
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)
    logistic_model.fit(X_train, y_train)
    y_prob = logistic_model.predict_proba(X_val)[:, 1]
    thresholds = [0.7,0.6,0.5, 0.4, 0.3, 0.2]
    print("\nTHRESHOLD ANALYSIS")
    print("=" * 65)
    for threshold in thresholds:

        # Convert probabilities into class predictions
        y_pred = (y_prob >= threshold).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_val, y_pred, labels=[0, 1]
        ).ravel()

        precision = precision_score(
            y_val, y_pred, zero_division=0
        )

        recall = recall_score(
            y_val, y_pred, zero_division=0
        )

        f1 = f1_score(
            y_val, y_pred, zero_division=0
        )

        print(f"\nThreshold: {threshold}")
        print(f"True Positives:  {tp}")
        print(f"False Positives: {fp}")
        print(f"True Negatives:  {tn}")
        print(f"False Negatives: {fn}")

        print(f"Precision: {precision:.4f}")
        print(f"Recall:    {recall:.4f}")
        print(f"F1-score:  {f1:.4f}")


if __name__ == "__main__":
    main()
