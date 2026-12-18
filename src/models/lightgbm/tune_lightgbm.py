import pandas as pd
import joblib

from pathlib import Path

from lightgbm import LGBMClassifier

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

MODEL_PATH = PROJECT_ROOT / "models" / "best_lightgbm.joblib"

RESULTS_PATH = (
    PROJECT_ROOT
    / "results"
    / "lightgbm_grid_search_results.csv"
)


def main():
    TARGET = "default payment next month"
    df = pd.read_excel(DATA_PATH, header=1)
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)
    lightgbm_pipeline = Pipeline([
        ("preprocessing", build_preprocessor("tree", "original")),

        ("classifier", LGBMClassifier(
            objective="binary",
            metric="binary_logloss",
            subsample_freq=1,
            random_state=42,
            n_jobs=1,
            verbose=-1
        ))
    ])
    param_grid = {
        "classifier__n_estimators": [200, 300],

        "classifier__learning_rate": [0.03, 0.05, 0.1],

        "classifier__num_leaves": [15, 31, 63],

        "classifier__min_child_samples": [10, 30],

        "classifier__subsample": [0.8, 1.0],

        "classifier__colsample_bytree": [0.8, 1.0],

        "classifier__reg_lambda": [0, 1]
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
        estimator=lightgbm_pipeline,
        param_grid=param_grid,
        scoring=scoring,
        refit="roc_auc",
        cv=cv,
        n_jobs=-1,
        verbose=2,
        return_train_score=True
    )
    print("\nStarting LightGBM GridSearchCV...")
    print("Configurations: 288")
    print("Cross-validation folds: 3")
    print("Total fits: 864")
    grid_search.fit(X_train, y_train)
    print("\n" + "=" * 70)
    print("LIGHTGBM GRID SEARCH RESULTS")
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
    print(f"\nCV results saved to: {RESULTS_PATH}")
    columns_to_show = [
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
    print("=" * 100)
    print(
        results[columns_to_show]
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
    print("BEST LIGHTGBM VALIDATION PERFORMANCE")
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
    print("\nBest LightGBM model saved successfully.")
    print(f"Saved at: {MODEL_PATH}")


if __name__ == "__main__":
    main()
