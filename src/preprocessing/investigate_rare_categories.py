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
    for column in ["EDUCATION", "MARRIAGE"]:
        print(f"\n{'=' * 50}")
        print(f"{column} CATEGORY ANALYSIS")
        print("=" * 50)

        summary = (
            df.groupby(column)[target]
            .agg(
                count="count",
                defaults="sum",
                default_rate="mean"
            )
        )

        summary["default_rate"] *= 100

        print(summary.round(2))


if __name__ == "__main__":
    main()
