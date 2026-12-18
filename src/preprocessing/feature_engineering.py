import pandas as pd


# Repayment-status columns used to build behaviour features
REPAYMENT_STATUS_COLUMNS = [
    "PAY_0",
    "PAY_2",
    "PAY_3",
    "PAY_4",
    "PAY_5",
    "PAY_6"
]

RECENT_DELAY_COLUMNS = ["PAY_0", "PAY_2", "PAY_3"]
OLDER_DELAY_COLUMNS = ["PAY_4", "PAY_5", "PAY_6"]

# Names of the features produced by add_repayment_features
REPAYMENT_ENGINEERED_FEATURES = [
    "delay_month_count",
    "severe_delay_count",
    "max_delay_status",
    "recent_delay_count",
    "older_delay_count"
]


def add_repayment_features(X):
    """
    Add repayment-behaviour features derived from the six
    PAY_* status columns.

    All inputs are expected to be raw (uncleaned) values.
    The function never uses the target column and does not
    modify the input DataFrame.
    """
    missing = [c for c in REPAYMENT_STATUS_COLUMNS if c not in X.columns]
    if missing:
        raise ValueError(
            f"Missing required repayment columns: {missing}"
        )

    X = X.copy()
    pay = X[REPAYMENT_STATUS_COLUMNS]

    X["delay_month_count"] = (pay > 0).sum(axis=1)
    X["severe_delay_count"] = (pay >= 2).sum(axis=1)
    X["max_delay_status"] = pay.max(axis=1)
    X["recent_delay_count"] = (
        X[RECENT_DELAY_COLUMNS] > 0
    ).sum(axis=1)
    X["older_delay_count"] = (
        X[OLDER_DELAY_COLUMNS] > 0
    ).sum(axis=1)

    return X


# --------------------------------------------------
# UTILIZATION FEATURES (Experiment 2)
# --------------------------------------------------

UTILIZATION_INPUT_COLUMNS = ["LIMIT_BAL"] + [
    f"BILL_AMT{i}" for i in range(1, 7)
]

MONTHLY_UTILIZATION_COLUMNS = [
    f"utilization_{i}" for i in range(1, 7)
]

UTILIZATION_ENGINEERED_FEATURES = (
    MONTHLY_UTILIZATION_COLUMNS
    + ["avg_utilization", "max_utilization", "min_utilization"]
)


def add_utilization_features(X):
    """
    Add credit-utilization features: each month's bill amount
    divided by the credit limit, plus summary statistics.

    - LIMIT_BAL == 0 yields utilization 0 for that row.
    - Ratios above 1.0 are NOT clipped.
    - Negative bill amounts produce negative ratios.
    - The input DataFrame is not modified and the target
    column is never used.
    """
    missing = [
        c for c in UTILIZATION_INPUT_COLUMNS if c not in X.columns
    ]
    if missing:
        raise ValueError(
            f"Missing required utilization columns: {missing}"
        )

    X = X.copy()

    limit = X["LIMIT_BAL"].astype(float)
    safe_limit = limit.where(limit != 0, 1.0)

    monthly = pd.DataFrame(index=X.index)
    for i in range(1, 7):
        bill = X[f"BILL_AMT{i}"].astype(float)
        ratio = bill / safe_limit
        # zero credit limit -> zero utilization
        ratio = ratio.where(limit != 0, 0.0)
        monthly[f"utilization_{i}"] = ratio

    X[MONTHLY_UTILIZATION_COLUMNS] = monthly
    X["avg_utilization"] = monthly.mean(axis=1)
    X["max_utilization"] = monthly.max(axis=1)
    X["min_utilization"] = monthly.min(axis=1)

    return X
