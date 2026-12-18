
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
    numerical_columns = [
        "LIMIT_BAL",
        "AGE",
        "BILL_AMT1",
        "BILL_AMT2",
        "BILL_AMT3",
        "BILL_AMT4",
        "BILL_AMT5",
        "BILL_AMT6",
        "PAY_AMT1",
        "PAY_AMT2",
        "PAY_AMT3",
        "PAY_AMT4",
        "PAY_AMT5",
        "PAY_AMT6"
    ]
    print("\nCORRELATION WITH DEFAULT TARGET")
    correlations = (
        df[numerical_columns + [target]]
        .corr()[target]
        .drop(target)
        .sort_values(ascending=False)
    )
    print(correlations)
    print("\nDEFAULT RATES ACROSS FEATURE RANGES")
    for column in numerical_columns:

        df["feature_group"] = pd.qcut(
            df[column],
            q=5,
            duplicates="drop"
        )

        summary = (
            df.groupby("feature_group", observed=True)[target]
            .agg(["count", "mean"])
        )

        summary["default_rate_percent"] = summary["mean"] * 100

        print(f"\n{column}")
        print(summary[["count", "default_rate_percent"]])
    print("\nOVERALL DEFAULT RATE")
    print(df[target].mean() * 100)


if __name__ == "__main__":
    main()
