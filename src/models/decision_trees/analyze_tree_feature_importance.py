import joblib
import pandas as pd
import matplotlib.pyplot as plt


def main():
    best_model = joblib.load(
        "models/best_decision_tree.joblib"
    )
    classifier = best_model.named_steps["classifier"]
    preprocessor = best_model.named_steps["preprocessing"]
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
    print("\n" + "=" * 60)
    print("DECISION TREE FEATURE IMPORTANCE")
    print("=" * 60)
    print(importance_df.to_string(index=False))
    top_features = importance_df.head(15).sort_values(
        by="importance",
        ascending=True
    )
    plt.figure(figsize=(10, 7))
    plt.barh(
        top_features["feature"],
        top_features["importance"]
    )
    plt.xlabel("Feature Importance")
    plt.ylabel("Feature")
    plt.title("Decision Tree - Top 15 Feature Importances")
    plt.tight_layout()
    plt.show()
    importance_df.to_csv(
        "results/decision_tree_feature_importance.csv",
        index=False
    )
    print("\nFeature importance saved.")
    from sklearn.inspection import permutation_importance
    from src.preprocessing.split_data import split_data
    DATA_PATH = "data/raw/default of credit card clients.xls"
    df = pd.read_excel(DATA_PATH, header=1)
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)
    permutation_result = permutation_importance(
        best_model,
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
    print("\n" + "=" * 60)
    print("PERMUTATION FEATURE IMPORTANCE")
    print("=" * 60)
    print(permutation_df.to_string(index=False))
    permutation_df.to_csv(
        "results/decision_tree_permutation_importance.csv",
        index=False
    )
    print("\nPermutation importance saved.")


if __name__ == "__main__":
    main()
