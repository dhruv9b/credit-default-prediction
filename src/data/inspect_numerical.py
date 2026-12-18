
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Resolve project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "default of credit card clients.xls"
)

REPORT_DIR = PROJECT_ROOT / "reports"


def main():
    REPORT_DIR.mkdir(exist_ok=True)
    df = pd.read_excel(DATA_PATH, header=1)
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
    numerical_df = df[numerical_columns]
    print("\nSTATISTICAL SUMMARY")
    print(numerical_df.describe().T)
    print("\nSKEWNESS")
    print(numerical_df.skew().sort_values(ascending=False))
    print("\nZERO VALUE COUNTS")
    print((numerical_df == 0).sum())
    print("\nNEGATIVE VALUE COUNTS")
    print((numerical_df < 0).sum())
    print("\nPRELIMINARY IQR OUTLIER COUNTS")
    for column in numerical_columns:
        q1 = numerical_df[column].quantile(0.25)
        q3 = numerical_df[column].quantile(0.75)

        iqr = q3 - q1

        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr

        outliers = (
            (numerical_df[column] < lower_bound)
            | (numerical_df[column] > upper_bound)
        )

        print(f"{column}: {outliers.sum()}")
    numerical_df.hist(
        bins=40,
        figsize=(16, 12),
        edgecolor="black"
    )
    plt.suptitle("Distributions of Numerical Features", fontsize=16)
    plt.tight_layout()
    plt.savefig(
        REPORT_DIR / "numerical_distributions.png",
        dpi=150
    )
    plt.show()
    fig, axes = plt.subplots(4, 4, figsize=(16, 12))
    axes = axes.flatten()
    for i, column in enumerate(numerical_columns):
        axes[i].boxplot(numerical_df[column])
        axes[i].set_title(column)
        axes[i].set_ylabel("Value")
    for i in range(len(numerical_columns), len(axes)):
        axes[i].set_visible(False)
    plt.suptitle("Boxplots of Numerical Features", fontsize=16)
    plt.tight_layout()
    plt.savefig(
        REPORT_DIR / "numerical_boxplots.png",
        dpi=150
    )
    plt.show()


if __name__ == "__main__":
    main()
