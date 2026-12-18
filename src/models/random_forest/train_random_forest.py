
import os
import joblib
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from src.preprocessing.preprocess import build_preprocessor
from src.preprocessing.split_data import split_data


def main():
    DATA_PATH = "data/raw/default of credit card clients.xls"
    df = pd.read_excel(DATA_PATH, header=1)
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)
    random_forest_model = Pipeline([
        ("preprocessing", build_preprocessor("tree", "original")),

        ("classifier", RandomForestClassifier(
            n_estimators=300,
            criterion="gini",
            max_depth=None,
            max_features="sqrt",
            min_samples_leaf=1,
            random_state=42,
            n_jobs=-1
        ))
    ])
    print("\nTraining Random Forest...")
    random_forest_model.fit(X_train, y_train)
    print("Training complete!")
    y_train_pred = random_forest_model.predict(X_train)
    y_val_pred = random_forest_model.predict(X_val)
    y_train_prob = random_forest_model.predict_proba(X_train)[:, 1]
    y_val_prob = random_forest_model.predict_proba(X_val)[:, 1]
    print("\n" + "=" * 60)
    print("RANDOM FOREST BASELINE RESULTS")
    print("=" * 60)
    print("\nTRAINING PERFORMANCE")
    print("Accuracy:",
          accuracy_score(y_train, y_train_pred))
    print("ROC-AUC:",
          roc_auc_score(y_train, y_train_prob))
    print("\nVALIDATION PERFORMANCE")
    print("Accuracy:",
          accuracy_score(y_val, y_val_pred))
    print("ROC-AUC:",
          roc_auc_score(y_val, y_val_prob))
    print("PR-AUC:",
          average_precision_score(y_val, y_val_prob))
    print("Precision:",
          precision_score(y_val, y_val_pred))
    print("Recall:",
          recall_score(y_val, y_val_pred))
    print("F1 Score:",
          f1_score(y_val, y_val_pred))
    print("\nCONFUSION MATRIX")
    print(confusion_matrix(y_val, y_val_pred))
    print("\nCLASSIFICATION REPORT")
    print(classification_report(y_val, y_val_pred))
    classifier = random_forest_model.named_steps["classifier"]
    print("\nMODEL DETAILS")
    print("Number of trees:", len(classifier.estimators_))
    print("Number of input features:", classifier.n_features_in_)
    os.makedirs("models", exist_ok=True)
    joblib.dump(
        random_forest_model,
        "models/random_forest_baseline.joblib"
    )
    print("\nRandom Forest model saved successfully!")


if __name__ == "__main__":
    main()
