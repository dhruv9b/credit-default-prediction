import numpy as np
import pandas as pd
import pytest

from src.preprocessing.feature_engineering import (
    add_repayment_features,
    REPAYMENT_STATUS_COLUMNS,
    REPAYMENT_ENGINEERED_FEATURES
)
from src.preprocessing.preprocess import build_preprocessor


PAY_COLS = REPAYMENT_STATUS_COLUMNS


def make_df(pay_rows):
    """Build a minimal DataFrame with the six PAY columns."""
    data = {c: [row[i] for row in pay_rows] for i, c in enumerate(PAY_COLS)}
    data["LIMIT_BAL"] = [10000] * len(pay_rows)
    data["SEX"] = [1] * len(pay_rows)
    data["EDUCATION"] = [2] * len(pay_rows)
    data["MARRIAGE"] = [2] * len(pay_rows)
    for c in [
        "AGE",
        "BILL_AMT1", "BILL_AMT2", "BILL_AMT3",
        "BILL_AMT4", "BILL_AMT5", "BILL_AMT6",
        "PAY_AMT1", "PAY_AMT2", "PAY_AMT3",
        "PAY_AMT4", "PAY_AMT5", "PAY_AMT6"
    ]:
        data[c] = [0] * len(pay_rows)
    return pd.DataFrame(data)


# --------------------------------------------------
# FEATURE CALCULATION TESTS
# --------------------------------------------------

def test_repayment_feature_calculations():
    df = make_df([
        # PAY_0, PAY_2, PAY_3, PAY_4, PAY_5, PAY_6
        [1, 0, 2, -1, 0, 3],   # delays: 1,0,2,-1,0,3
        [0, 0, 0, 0, 0, 0],    # no delays
        [-2, 1, 0, 0, 2, 0],   # -2,1,0,0,2,0
    ])

    out = add_repayment_features(df)

    # Row 0: positives = PAY_0(1), PAY_3(2), PAY_6(3) -> 3
    #         >=2 = PAY_3, PAY_6 -> 2 ; max = 3
    #         recent (PAY_0,PAY_2,PAY_3) positives = 2
    #         older (PAY_4,PAY_5,PAY_6) positives = 1 (PAY_6)
    assert out.loc[0, "delay_month_count"] == 3
    assert out.loc[0, "severe_delay_count"] == 2
    assert out.loc[0, "max_delay_status"] == 3
    assert out.loc[0, "recent_delay_count"] == 2
    assert out.loc[0, "older_delay_count"] == 1

    # Row 1: all zero / negative -> all features 0 except max
    assert out.loc[1, "delay_month_count"] == 0
    assert out.loc[1, "severe_delay_count"] == 0
    assert out.loc[1, "max_delay_status"] == 0
    assert out.loc[1, "recent_delay_count"] == 0
    assert out.loc[1, "older_delay_count"] == 0

    # Row 2: positives = PAY_2(1), PAY_5(2) -> 2
    #         >=2 = PAY_5 -> 1 ; max = 2
    #         recent positives = PAY_2 -> 1
    #         older positives = PAY_5 -> 1
    assert out.loc[2, "delay_month_count"] == 2
    assert out.loc[2, "severe_delay_count"] == 1
    assert out.loc[2, "max_delay_status"] == 2
    assert out.loc[2, "recent_delay_count"] == 1
    assert out.loc[2, "older_delay_count"] == 1


def test_negative_statuses_not_counted_as_delays():
    df = make_df([[-2, -1, 0, 0, 0, 0]])
    out = add_repayment_features(df)

    assert out.loc[0, "delay_month_count"] == 0
    assert out.loc[0, "severe_delay_count"] == 0
    assert out.loc[0, "max_delay_status"] == 0


def test_all_engineered_columns_present():
    df = make_df([[0] * 6])
    out = add_repayment_features(df)

    for col in REPAYMENT_ENGINEERED_FEATURES:
        assert col in out.columns

    # original columns preserved
    for col in df.columns:
        assert col in out.columns


# --------------------------------------------------
# MISSING COLUMN HANDLING
# --------------------------------------------------

def test_missing_repayment_column_raises():
    df = make_df([[0] * 6]).drop(columns=["PAY_3"])

    with pytest.raises(ValueError, match="PAY_3"):
        add_repayment_features(df)


def test_missing_multiple_columns_raises():
    df = make_df([[0] * 6]).drop(columns=["PAY_0", "PAY_6"])

    with pytest.raises(ValueError) as exc_info:
        add_repayment_features(df)

    assert "PAY_0" in str(exc_info.value)
    assert "PAY_6" in str(exc_info.value)


# --------------------------------------------------
# TARGET IS NOT USED / INPUT NOT MUTATED
# --------------------------------------------------

def test_target_column_not_used():
    df = make_df([[1, 0, 2, 0, 0, 1]])

    df_with_target = df.copy()
    df_with_target["default payment next month"] = [1]
    df_with_target["ID"] = [999]

    out_without = add_repayment_features(df)
    out_with = add_repayment_features(df_with_target)

    feature_cols = REPAYMENT_ENGINEERED_FEATURES
    pd.testing.assert_series_equal(
        out_without[feature_cols].iloc[0],
        out_with[feature_cols].iloc[0],
        check_names=False
    )

    # engineered values must not depend on target value
    df_with_target["default payment next month"] = [0]
    out_with2 = add_repayment_features(df_with_target)
    pd.testing.assert_series_equal(
        out_with[feature_cols].iloc[0],
        out_with2[feature_cols].iloc[0],
        check_names=False
    )


def test_input_dataframe_not_modified():
    df = make_df([[1, 0, 2, 0, 0, 1]])
    original_cols = list(df.columns)
    original_values = df.copy()

    add_repayment_features(df)

    assert list(df.columns) == original_cols
    pd.testing.assert_frame_equal(df, original_values)


# --------------------------------------------------
# PIPELINE INTEGRATION
# --------------------------------------------------

def test_tree_pipeline_produces_engineered_features():
    df = make_df([
        [1, 0, 2, 0, 0, 1],
        [0, 0, 0, 0, 0, 0],
        [-1, 1, 0, 2, 0, 0],
    ])

    prep = build_preprocessor("tree", "repayment")
    X_transformed = prep.fit_transform(df)

    feature_names = (
        prep
        .named_steps["encoding_scaling"]
        .get_feature_names_out()
    )

    for name in REPAYMENT_ENGINEERED_FEATURES:
        assert f"engineered__{name}" in feature_names

    # transformed output is a 2-D array with one row per input
    assert X_transformed.shape[0] == 3
    assert X_transformed.ndim == 2


def test_linear_pipeline_scales_engineered_features():
    df = make_df([
        [1, 0, 2, 0, 0, 1],
        [0, 0, 0, 0, 0, 0],
        [-1, 1, 0, 2, 0, 0],
        [0, 1, 1, 0, 1, 0],
    ])

    prep = build_preprocessor("linear", "repayment")
    X_transformed = prep.fit_transform(df)

    feature_names = (
        prep
        .named_steps["encoding_scaling"]
        .get_feature_names_out()
    )

    for name in REPAYMENT_ENGINEERED_FEATURES:
        assert f"engineered__{name}" in feature_names

    assert X_transformed.shape[0] == 4
    assert X_transformed.ndim == 2


def test_pipelines_preserve_original_pay_columns():
    df = make_df([[1, 0, 2, 0, 0, 1]])

    for prep in (
        build_preprocessor("tree", "repayment"),
        build_preprocessor("linear", "repayment")
    ):
        prep.fit(df)
        names = (
            prep
            .named_steps["encoding_scaling"]
            .get_feature_names_out()
        )
        for col in PAY_COLS:
            assert f"repayment__{col}" in names
