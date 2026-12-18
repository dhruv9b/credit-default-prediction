
import pandas as pd
import joblib

from pathlib import Path
from sklearn.inspection import permutation_importance
from src.preprocessing.split_data import split_data


def main():
    df = pd.read_excel(
        "data/raw/default of credit card clients.xls",
        header=1
    )
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)
    model = joblib.load("models/best_random_forest.joblib")
    Path("results").mkdir(exist_ok=True)
    classifier = model.named_steps["classifier"]
    preprocessor = model.named_steps["preprocessing"]
    feature_names = (
        preprocessor
        .named_steps["encoding_scaling"]
        .get_feature_names_out()
    )
    importances = classifier.feature_importances_
    importance_df = pd.DataFrame({
        "feature": feature_names,
        "importance": importances
    })
    importance_df = importance_df.sort_values(
        by="importance",
        ascending=False
    )
    print("\nRANDOM FOREST IMPURITY FEATURE IMPORTANCE")
    print("=" * 70)
    print(importance_df.head(20).to_string(index=False))
    importance_df.to_csv(
        "results/random_forest_impurity_importance.csv",
        index=False
    )
    permutation_result = permutation_importance(
        model,
        X_val,
        y_val,
        scoring="roc_auc",
        n_repeats=10,
        random_state=42,
        n_jobs=-1
    )
    permutation_df = pd.DataFrame({
        "feature": X_val.columns,
        "importance_mean": permutation_result.importances_mean,
        "importance_std": permutation_result.importances_std
    })
    permutation_df = permutation_df.sort_values(
        by="importance_mean",
        ascending=False
    )
    print("\nRANDOM FOREST PERMUTATION FEATURE IMPORTANCE")
    print("=" * 70)
    print(permutation_df.to_string(index=False))
    permutation_df.to_csv(
        "results/random_forest_permutation_importance.csv",
        index=False
    )
    print("\nFeature importance analysis completed.")


if __name__ == "__main__":
    main()
