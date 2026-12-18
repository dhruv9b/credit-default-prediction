import pandas as pd

from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import ParameterGrid
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score
)

from src.preprocessing.split_data import split_data
from src.preprocessing.preprocess import build_preprocessor


def main():
    DATA_PATH = "data/raw/default of credit card clients.xls"
    df = pd.read_excel(DATA_PATH, header=1)
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)
    param_grid = {
        "max_depth": [3, 5, 8, 10, 15],
        "min_samples_split": [2, 50, 100],
        "min_samples_leaf": [10, 25, 50, 100]
    }
    results = []
    for params in ParameterGrid(param_grid):

        model = Pipeline([
            ("preprocessing", build_preprocessor("tree", "original")),
            ("classifier", DecisionTreeClassifier(
                criterion="gini",
                random_state=42,
                **params
            ))
        ])

        # Train
        model.fit(X_train, y_train)

        # Training predictions
        train_pred = model.predict(X_train)

        # Validation predictions
        y_pred = model.predict(X_val)
        y_prob = model.predict_proba(X_val)[:, 1]

        # Extract classifier
        classifier = model.named_steps["classifier"]

        results.append({
            **params,

            "train_accuracy": accuracy_score(y_train, train_pred),
            "val_accuracy": accuracy_score(y_val, y_pred),

            "roc_auc": roc_auc_score(y_val, y_prob),
            "pr_auc": average_precision_score(y_val, y_prob),

            "precision": precision_score(
                y_val, y_pred, zero_division=0
            ),
            "recall": recall_score(
                y_val, y_pred, zero_division=0
            ),
            "f1": f1_score(
                y_val, y_pred, zero_division=0
            ),

            "tree_depth": classifier.get_depth(),
            "leaves": classifier.get_n_leaves()
        })
    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values(
        by="roc_auc",
        ascending=False
    )
    print("\nDECISION TREE HYPERPARAMETER EXPERIMENTS")
    print("=" * 100)
    print("Configurations tested:", len(results_df))
    print("\nTOP 10 CONFIGURATIONS BY VALIDATION ROC-AUC")
    print("=" * 100)
    print(results_df.head(10).to_string(index=False))
    best_f1 = results_df.loc[results_df["f1"].idxmax()]
    print("\nBEST CONFIGURATION BY VALIDATION F1")
    print("=" * 100)
    print(best_f1.to_string())
    results_df.to_csv(
        "results/decision_tree_tuning_results.csv",
        index=False
    )

if __name__ == "__main__":
    main()
