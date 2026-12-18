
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
    pay_columns = [
        "PAY_0",
        "PAY_2",
        "PAY_3",
        "PAY_4",
        "PAY_5",
        "PAY_6"
    ]
    print("\nREPAYMENT STATUS CORRELATION")
    print(df[pay_columns].corr().round(3))
    print("\nAVERAGE REPAYMENT STATUS")
    print(df[pay_columns].mean().round(3))
    print("\nNUMBER OF MONTHS WITH PAYMENT DELAYS")
    delay_counts = (df[pay_columns] > 0).sum(axis=1)
    print(delay_counts.value_counts().sort_index())
    print("\nDEFAULT RATE BY NUMBER OF DELAYED MONTHS")
    summary = (
        df.assign(delayed_months=delay_counts)
        .groupby("delayed_months")[
            "default payment next month"
        ]
        .agg(["count", "mean"])
    )
    summary["default_rate_percent"] = summary["mean"] * 100
    print(summary[["count", "default_rate_percent"]].round(2))


if __name__ == "__main__":
    main()
