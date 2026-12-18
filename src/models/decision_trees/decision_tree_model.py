from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import Pipeline

from src.preprocessing.preprocess import build_preprocessor


def main():
    decision_tree_model = Pipeline([
        ("preprocessing", build_preprocessor("tree", "original")),
        ("classifier", DecisionTreeClassifier(
            criterion="gini",
            random_state=42
        ))
    ])


if __name__ == "__main__":
    main()
