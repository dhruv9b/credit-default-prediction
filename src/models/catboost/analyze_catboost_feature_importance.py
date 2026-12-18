
import pandas as pd
import matplotlib.pyplot as plt

from joblib import load
from sklearn.inspection import permutation_importance

from src.preprocessing.split_data import split_data


def main():
    DATA_PATH = "data/raw/default of credit card clients.xls"
    df = pd.read_excel(DATA_PATH, header=1)
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)
    model = load("models/best_catboost_regularized.joblib")
    preprocessor = model.named_steps["preprocessing"]
    classifier = model.named_steps["classifier"]
    feature_names = (
        preprocessor
        .named_steps["encoding_scaling"]
        .get_feature_names_out()
    )
    importance_df = pd.DataFrame({
        "feature": feature_names,
        "importance": classifier.feature_importances_
    })
    importance_df = importance_df.sort_values(
        by="importance",
        ascending=False
    )
    print("\n" + "=" * 70)
    print("CATBOOST BUILT-IN FEATURE IMPORTANCE")
    print("=" * 70)
    print(importance_df.head(20).to_string(index=False))
    importance_df.to_csv(
        "results/catboost_builtin_feature_importance.csv",
        index=False
    )
    top_features = importance_df.head(15).sort_values(
        by="importance"
    )
    plt.figure(figsize=(10, 7))
    plt.barh(
        top_features["feature"],
        top_features["importance"]
    )
    plt.xlabel("Feature Importance (PredictionValuesChange default)")
    plt.ylabel("Feature")
    plt.title("CatBoost Built-in Feature Importance")
    plt.tight_layout()
    plt.savefig(
        "results/catboost_builtin_feature_importance.png"
    )
    plt.show()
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
    print("\n" + "=" * 70)
    print("CATBOOST PERMUTATION FEATURE IMPORTANCE")
    print("=" * 70)
    print(permutation_df.to_string(index=False))
    permutation_df.to_csv(
        "results/catboost_permutation_feature_importance.csv",
        index=False
    )
    top_permutation = permutation_df.head(15).sort_values(
        by="importance_mean"
    )
    plt.figure(figsize=(10, 7))
    plt.barh(
        top_permutation["feature"],
        top_permutation["importance_mean"],
        xerr=top_permutation["importance_std"]
    )
    plt.xlabel("Decrease in Validation ROC-AUC")
    plt.ylabel("Feature")
    plt.title("CatBoost Permutation Feature Importance")
    plt.tight_layout()
    plt.savefig(
        "results/catboost_permutation_feature_importance.png"
    )
    plt.show()
    print("\nCatBoost feature importance analysis completed.")


if __name__ == "__main__":
    main()
