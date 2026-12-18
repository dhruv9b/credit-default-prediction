
import os
import joblib
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV, StratifiedKFold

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
    random_forest_pipeline = Pipeline([
        ("preprocessing", build_preprocessor("tree", "original")),

        ("classifier", RandomForestClassifier(
            random_state=42,
            n_jobs=-1
        ))
    ])
    param_grid = {
        "classifier__n_estimators": [200],

        "classifier__max_depth": [8, 12, None],

        "classifier__min_samples_split": [50, 100],

        "classifier__min_samples_leaf": [10, 25],

        "classifier__max_features": ["sqrt", "log2"]
    }
    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )
    scoring = {
        "roc_auc": "roc_auc",
        "pr_auc": "average_precision",
        "f1": "f1",
        "precision": "precision",
        "recall": "recall"
    }
    grid_search = GridSearchCV(
        estimator=random_forest_pipeline,
        param_grid=param_grid,
        scoring=scoring,
        refit="roc_auc",
        cv=cv,
        n_jobs=-1,
        verbose=2,
        return_train_score=True
    )
    print("\nStarting Random Forest GridSearchCV...")
    print("Configurations:", 24)
    print("Total fits:", 24 * 5)
    grid_search.fit(X_train, y_train)
    print("\nGridSearchCV complete!")
    print("\n" + "=" * 65)
    print("RANDOM FOREST GRID SEARCH RESULTS")
    print("=" * 65)
    print("\nBest Parameters:")
    print(grid_search.best_params_)
    print("\nBest Mean CV ROC-AUC:")
    print(grid_search.best_score_)
    results_df = pd.DataFrame(grid_search.cv_results_)
    results_df = results_df.sort_values(
        by="mean_test_roc_auc",
        ascending=False
    )
    columns_to_display = [
        "param_classifier__max_depth",
        "param_classifier__min_samples_split",
        "param_classifier__min_samples_leaf",
        "param_classifier__max_features",
        "mean_train_roc_auc",
        "mean_test_roc_auc",
        "std_test_roc_auc",
        "mean_test_pr_auc",
        "mean_test_f1",
        "mean_test_precision",
        "mean_test_recall"
    ]
    print("\nTOP 10 CONFIGURATIONS")
    print(
        results_df[columns_to_display]
        .head(10)
        .to_string(index=False)
    )
    os.makedirs("results", exist_ok=True)
    results_df.to_csv(
        "results/random_forest_grid_search_results.csv",
        index=False
    )
    best_model = grid_search.best_estimator_
    y_train_pred = best_model.predict(X_train)
    y_val_pred = best_model.predict(X_val)
    y_train_prob = best_model.predict_proba(X_train)[:, 1]
    y_val_prob = best_model.predict_proba(X_val)[:, 1]
    print("\n" + "=" * 65)
    print("BEST RANDOM FOREST - TRAINING PERFORMANCE")
    print("=" * 65)
    print("Accuracy:", accuracy_score(y_train, y_train_pred))
    print("ROC-AUC:", roc_auc_score(y_train, y_train_prob))
    print("\n" + "=" * 65)
    print("BEST RANDOM FOREST - VALIDATION PERFORMANCE")
    print("=" * 65)
    print("Accuracy:", accuracy_score(y_val, y_val_pred))
    print("ROC-AUC:", roc_auc_score(y_val, y_val_prob))
    print("PR-AUC:", average_precision_score(y_val, y_val_prob))
    print("Precision:", precision_score(y_val, y_val_pred))
    print("Recall:", recall_score(y_val, y_val_pred))
    print("F1 Score:", f1_score(y_val, y_val_pred))
    print("\nCONFUSION MATRIX")
    print(confusion_matrix(y_val, y_val_pred))
    print("\nCLASSIFICATION REPORT")
    print(classification_report(y_val, y_val_pred))
    os.makedirs("models", exist_ok=True)
    joblib.dump(
        best_model,
        "models/best_random_forest.joblib"
    )
    print("\nBest Random Forest saved successfully!")


if __name__ == "__main__":
    main()
