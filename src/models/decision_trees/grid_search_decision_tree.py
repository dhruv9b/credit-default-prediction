import joblib
import os
import pandas as pd

from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score
)

from src.preprocessing.preprocess import build_preprocessor
from src.preprocessing.split_data import split_data


def main():
    DATA_PATH = "data/raw/default of credit card clients.xls"
    df = pd.read_excel(DATA_PATH, header=1)
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)
    model = Pipeline([
        ("preprocessing", build_preprocessor("tree", "original")),
        ("classifier", DecisionTreeClassifier(random_state=42))
    ])
    param_grid = {
        "classifier__criterion": ["gini", "entropy"],
        "classifier__max_depth": [3, 5, 8, 10, 15],
        "classifier__min_samples_split": [2, 50, 100],
        "classifier__min_samples_leaf": [10, 25, 50, 100]
    }
    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )
    grid_search = GridSearchCV(
        estimator=model,
        param_grid=param_grid,
        scoring={
            "roc_auc": "roc_auc",
            "pr_auc": "average_precision",
            "f1": "f1",
            "precision": "precision",
            "recall": "recall"
        },
        refit="roc_auc",
        cv=cv,
        n_jobs=-1,
        verbose=1,
        return_train_score=True
    )
    grid_search.fit(X_train, y_train)
    print("Best model saved.")
    print("\n" + "=" * 60)
    print("GRID SEARCH RESULTS")
    print("=" * 60)
    print("\nBest parameters:")
    print(grid_search.best_params_)
    print("\nBest mean CV ROC-AUC:")
    print(grid_search.best_score_)
    results_df = pd.DataFrame(grid_search.cv_results_)
    top_results = results_df.sort_values(
        by="mean_test_roc_auc",
        ascending=False
    )
    columns = [
        "param_classifier__criterion",
        "param_classifier__max_depth",
        "param_classifier__min_samples_split",
        "param_classifier__min_samples_leaf",
        "mean_test_roc_auc",
        "std_test_roc_auc",
        "mean_test_pr_auc",
        "mean_test_f1",
        "mean_test_precision",
        "mean_test_recall"
    ]
    print("\nTop 10 configurations by CV ROC-AUC:")
    print(top_results[columns].head(10).to_string(index=False))
    best_model = grid_search.best_estimator_
    os.makedirs("models", exist_ok=True)
    joblib.dump(
        best_model,
        "models/best_decision_tree.joblib"
    )
    y_val_prob = best_model.predict_proba(X_val)[:, 1]
    y_val_pred = best_model.predict(X_val)
    print("\n" + "=" * 60)
    print("SEPARATE VALIDATION RESULTS")
    print("=" * 60)
    print("Accuracy:", accuracy_score(y_val, y_val_pred))
    print("ROC-AUC:", roc_auc_score(y_val, y_val_prob))
    print("PR-AUC:", average_precision_score(y_val, y_val_prob))
    print("Precision:", precision_score(y_val, y_val_pred, zero_division=0))
    print("Recall:", recall_score(y_val, y_val_pred, zero_division=0))
    print("F1:", f1_score(y_val, y_val_pred, zero_division=0))
    print("\nTree depth:",
          best_model.named_steps["classifier"].get_depth())
    print("Number of leaves:",
          best_model.named_steps["classifier"].get_n_leaves())
    results_df.to_csv(
        "results/decision_tree_grid_search_results.csv",
        index=False
    )
    print("\nGrid search results saved.")


if __name__ == "__main__":
    main()
