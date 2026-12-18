
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    average_precision_score
)

from src.preprocessing.split_data import split_data
from src.models.decision_trees.decision_tree_model import decision_tree_model


def main():
    DATA_PATH = "data/raw/default of credit card clients.xls"
    df = pd.read_excel(DATA_PATH, header=1)
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)
    decision_tree_model.fit(X_train, y_train)
    y_pred = decision_tree_model.predict(X_val)
    y_prob = decision_tree_model.predict_proba(X_val)[:, 1]
    print("\nDECISION TREE VALIDATION RESULTS")
    print("=" * 60)
    print("Accuracy:", accuracy_score(y_val, y_pred))
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_val, y_pred))
    print("\nClassification Report:")
    print(classification_report(y_val, y_pred, zero_division=0))
    print("ROC-AUC:", roc_auc_score(y_val, y_prob))
    print(
        "PR-AUC (Average Precision):",
        average_precision_score(y_val, y_prob)
    )


if __name__ == "__main__":
    main()
