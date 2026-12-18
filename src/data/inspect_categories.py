
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "default of credit card clients.xls"
)


def main():
    df = pd.read_excel(DATA_PATH, header=1)
    categorical_columns = [
        "SEX",
        "EDUCATION",
        "MARRIAGE"
    ]
    payment_columns = [
        "PAY_0",
        "PAY_2",
        "PAY_3",
        "PAY_4",
        "PAY_5",
        "PAY_6"
    ]
    print("DEMOGRAPHIC CATEGORIES")
    for column in categorical_columns:
        print(f"\n{column}")
        print(df[column].value_counts().sort_index())
    print("\nREPAYMENT STATUS CATEGORIES")
    for column in payment_columns:
        print(f"\n{column}")
        print(df[column].value_counts().sort_index())

if __name__ == "__main__":
    main()
