import pandas as pd
from pathlib import Path

from src.preprocessing.preprocess import clean_categorical_features

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "default of credit card clients.xls"
)


def main():
    df = pd.read_excel(DATA_PATH, header=1)
    target = "default payment next month"
    X = df.drop(columns=[target, "ID"])
    y = df[target]
    X_clean = clean_categorical_features(X)
    for column in ["EDUCATION", "MARRIAGE"]:
        print(f"\n{column} AFTER CLEANING")
        print(X_clean[column].value_counts().sort_index())
    print("\nOriginal dataset rows:", len(df))
    print("Cleaned dataset rows:", len(X_clean))
    print(
        "\nOriginal dataset unchanged:",
        df["EDUCATION"].value_counts().sort_index().to_dict()
    )


if __name__ == "__main__":
    main()
