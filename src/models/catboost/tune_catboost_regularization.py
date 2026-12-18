import pandas as pd
import joblib

from pathlib import Path

from catboost import CatBoostClassifier

from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from src.preprocessing.split_data import split_data
from src.preprocessing.preprocess import build_preprocessor


# --------------------------------------------------
# PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "default of credit card clients.xls"
)

MODEL_PATH = (
    PROJECT_ROOT / "models" / "best_catboost_regularized_corrected.joblib"
)

RESULTS_PATH = (
    PROJECT_ROOT
    / "results"
    / "catboost_regularization_results_corrected.csv"
)


def main():
    df = pd.read_excel(DATA_PATH, header=1)
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)
    pipeline = Pipeline([
        ("preprocessing", build_preprocessor("tree", "original")),

        ("classifier", CatBoostClassifier(
            loss_function="Logloss",
            eval_metric="AUC",

            iterations=300,
            learning_rate=0.03,
            depth=6,
            grow_policy="SymmetricTree",

            random_seed=42,
            thread_count=1,
            verbose=False,
            allow_writing_files=False
        ))
    ])
    param_grid = {
        "classifier__leaf_estimation_iterations": [1, 5, 10],

        "classifier__l2_leaf_reg": [1, 5, 10],

        "classifier__random_strength": [0, 1, 5]
    }
    cv = StratifiedKFold(
        n_splits=3,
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
        estimator=pipeline,
        param_grid=param_grid,
        scoring=scoring,
        refit="roc_auc",
        cv=cv,
        n_jobs=-1,
        verbose=2,
        return_train_score=True
    )
    print("\nStarting CatBoost regularization search...")
    print("Configurations: 27")
    print("CV folds: 3")
    print("Total fits: 81")
    grid_search.fit(X_train, y_train)
    print("\n" + "=" * 70)
    print("CATBOOST REGULARIZATION SEARCH")
    print("=" * 70)
    print("\nBest Parameters:")
    print(grid_search.best_params_)
    print("\nBest Mean CV ROC-AUC:")
    print(grid_search.best_score_)
    results = pd.DataFrame(grid_search.cv_results_)
    results = results.sort_values(
        by="rank_test_roc_auc"
    )
    RESULTS_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )
    results.to_csv(RESULTS_PATH, index=False)
    columns = [
        "params",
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
        results[columns]
        .head(10)
        .to_string(index=False)
    )
    best_model = grid_search.best_estimator_
    probabilities = best_model.predict_proba(X_val)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)
    accuracy = accuracy_score(y_val, predictions)
    roc_auc = roc_auc_score(y_val, probabilities)
    pr_auc = average_precision_score(y_val, probabilities)
    precision = precision_score(
        y_val, predictions, zero_division=0
    )
    recall = recall_score(
        y_val, predictions, zero_division=0
    )
    f1 = f1_score(
        y_val, predictions, zero_division=0
    )
    tn, fp, fn, tp = confusion_matrix(
        y_val, predictions, labels=[0, 1]
    ).ravel()
    print("\n" + "=" * 70)
    print("REGULARIZED CATBOOST VALIDATION PERFORMANCE")
    print("=" * 70)
    print(f"Accuracy  : {accuracy:.4f}")
    print(f"ROC-AUC   : {roc_auc:.4f}")
    print(f"PR-AUC    : {pr_auc:.4f}")
    print(f"Precision : {precision:.4f}")
    print(f"Recall    : {recall:.4f}")
    print(f"F1-score  : {f1:.4f}")
    print("\nConfusion Matrix:")
    print(f"TN: {tn} | FP: {fp}")
    print(f"FN: {fn} | TP: {tp}")
    MODEL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )
    joblib.dump(best_model, MODEL_PATH)
    print("\nRegularized CatBoost saved successfully.")
    print(f"Saved at: {MODEL_PATH}")


if __name__ == "__main__":
    main()
