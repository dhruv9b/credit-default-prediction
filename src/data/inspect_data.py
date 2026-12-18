
import pandas as pd
from pathlib import Path

# Resolve project root independently of terminal location
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = PROJECT_ROOT / "data" / "raw" / "default of credit card clients.xls"


def main():
    df = pd.read_excel(DATA_PATH, header=1)
    print("Dataset shape:", df.shape)
    print("\nFirst five rows:")
    print(df.head())
    print("\nColumn names:")
    print(df.columns.tolist())
    print("\nData types:")
    print(df.dtypes)
    print("\nMissing values:")
    print(df.isnull().sum())
    print("\nDuplicate rows:", df.duplicated().sum())
    target = "default payment next month"
    print("\nTarget distribution:")
    print(df[target].value_counts())
    print("\nTarget percentages:")
    print(df[target].value_counts(normalize=True) * 100)


if __name__ == "__main__":
    main()
