import pandas as pd

from src.preprocessing.split_data import split_data
from src.models.decision_trees.decision_tree_model import decision_tree_model


def main():
    DATA_PATH = "data/raw/default of credit card clients.xls"
    df = pd.read_excel(DATA_PATH, header=1)
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)
    decision_tree_model.fit(X_train, y_train)
    classifier = decision_tree_model.named_steps["classifier"]
    print("\nDECISION TREE TRAINING")
    print("=" * 60)
    print("Training samples:", len(X_train))
    print("Validation samples:", len(X_val))
    print("Test samples:", len(X_test))
    print("Training accuracy:", classifier.score(
        decision_tree_model.named_steps["preprocessing"].transform(X_train),
        y_train
    ))
    print("Tree depth:", classifier.get_depth())
    print("Number of leaves:", classifier.get_n_leaves())
    print("Number of features:", classifier.n_features_in_)


if __name__ == "__main__":
    main()
