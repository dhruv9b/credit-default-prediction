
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
    target = "default payment next month"
    categorical_columns = [
        "SEX",
        "EDUCATION",
        "MARRIAGE",
        "PAY_0",
        "PAY_2",
        "PAY_3",
        "PAY_4",
        "PAY_5",
        "PAY_6"
    ]
    for column in categorical_columns:

        summary = (
            df.groupby(column)[target]
            .agg(["count", "mean"])
        )

        summary["default_rate_percent"] = summary["mean"] * 100

        print(f"\n{'=' * 50}")
        print(f"FEATURE: {column}")
        print(summary[["count", "default_rate_percent"]])


if __name__ == "__main__":
    main()
