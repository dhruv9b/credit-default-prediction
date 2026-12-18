import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

from src.preprocessing.preprocess import build_preprocessor
import src.preprocessing.preprocess as preprocessing_module


def main():
    linear_preprocessor = build_preprocessor("linear", "original")
    tree_preprocessor = build_preprocessor("tree", "original")
    print("IMPORTED FILE:")
    print(preprocessing_module.__file__)
    print("\nIMPORTED OBJECT:")
    print(type(linear_preprocessor))
    PROJECT_ROOT = Path(__file__).resolve().parents[2]
    DATA_PATH = (
        PROJECT_ROOT
        / "data"
        / "raw"
        / "default of credit card clients.xls"
    )
    df = pd.read_excel(DATA_PATH, header=1)
    target = "default payment next month"
    X = df.drop(columns=[target, "ID"])
    y = df[target]
    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.30,
        stratify=y,
        random_state=42
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        stratify=y_temp,
        random_state=42
    )
    X_train_linear = linear_preprocessor.fit_transform(X_train)
    X_val_linear = linear_preprocessor.transform(X_val)
    X_train_tree = tree_preprocessor.fit_transform(X_train)
    X_val_tree = tree_preprocessor.transform(X_val)
    print("\nLINEAR PREPROCESSING")
    print("Training shape:", X_train_linear.shape)
    print("Validation shape:", X_val_linear.shape)
    print("\nTREE PREPROCESSING")
    print("Training shape:", X_train_tree.shape)
    print("Validation shape:", X_val_tree.shape)
    print("\nMissing values after preprocessing:")
    print("Linear:", pd.isna(X_train_linear).sum())
    print("Tree:", pd.isna(X_train_tree).sum())
    print("\nOriginal category values in training data:")
    print("EDUCATION:", sorted(X_train["EDUCATION"].unique()))
    print("MARRIAGE:", sorted(X_train["MARRIAGE"].unique()))
    print("\nTest set remains separate:")
    print("Test shape:", X_test.shape)
    print("Test target shape:", y_test.shape)
    print("\nPREPROCESSOR OBJECT CHECK")
    print("Linear type:", type(linear_preprocessor))
    print("Tree type:", type(tree_preprocessor))
    print("Linear steps:", linear_preprocessor.named_steps.keys())
    print("Tree steps:", tree_preprocessor.named_steps.keys())
    print("\nCLEANING VERIFICATION")
    cleaned_train = linear_preprocessor.named_steps[
        "cleaning"
    ].transform(X_train)
    print("EDUCATION:", sorted(cleaned_train["EDUCATION"].unique()))
    print("MARRIAGE:", sorted(cleaned_train["MARRIAGE"].unique()))
    print("\nENCODER CATEGORIES")
    encoder = linear_preprocessor.named_steps[
        "encoding_scaling"
    ].named_transformers_["categorical"]
    for feature, categories in zip(
        ["SEX", "EDUCATION", "MARRIAGE"],
        encoder.categories_
    ):
        print(feature, categories)

if __name__ == "__main__":
    main()
