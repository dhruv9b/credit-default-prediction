
import pandas as pd
from sklearn.model_selection import train_test_split

TARGET = "default payment next month"
ID_COLUMN = "ID"


def split_data(df, random_state=42):
    """
    Split the dataset into stratified training, validation, and test sets.

    Returns:
        X_train, X_val, X_test,
        y_train, y_val, y_test
    """

    X = df.drop(columns=[TARGET, ID_COLUMN])
    y = df[TARGET]

    # First split: 70% training, 30% temporary
    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.30,
        stratify=y,
        random_state=random_state
    )

    # Second split: 15% validation, 15% test
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        stratify=y_temp,
        random_state=random_state
    )

    return X_train, X_val, X_test, y_train, y_val, y_test


if __name__ == "__main__":
    from pathlib import Path

    DATA_PATH = Path("data/raw/default of credit card clients.xls")

    df = pd.read_excel(DATA_PATH, header=1)

    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)

    print("DATA SPLIT VERIFICATION")
    print("=" * 40)

    print("Training:", X_train.shape, y_train.shape)
    print("Validation:", X_val.shape, y_val.shape)
    print("Test:", X_test.shape, y_test.shape)

    print("\nTarget distribution:")
    for name, target in [
        ("Train", y_train),
        ("Validation", y_val),
        ("Test", y_test)
    ]:
        print(f"\n{name}:")
        print(target.value_counts(normalize=True).sort_index())
