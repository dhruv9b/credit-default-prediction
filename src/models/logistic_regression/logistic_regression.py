
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.preprocessing.preprocess import build_preprocessor


# Build the complete Logistic Regression pipeline
logistic_model = Pipeline([
    ("preprocessing", build_preprocessor("linear", "original")),
    ("classifier", LogisticRegression(
        max_iter=1000,
        random_state=42
    ))
])


if __name__ == "__main__":
    print("LOGISTIC REGRESSION BASELINE")
    print("=" * 40)

    print(logistic_model)

