import numpy as np
import pandas as pd
import pytest

from src.preprocessing.feature_engineering import (
    add_utilization_features,
    UTILIZATION_INPUT_COLUMNS,
    UTILIZATION_ENGINEERED_FEATURES
)
from src.preprocessing.preprocess import build_preprocessor


def make_df(limit_bal, bill_rows):
    """Build a minimal DataFrame for utilization tests.

    limit_bal: list of credit limits, one per row
    bill_rows: list of rows; each row is a list of 6 bill amounts
              ordered BILL_AMT1..BILL_AMT6
    """
    n = len(limit_bal)
    assert all(len(r) == 6 for r in bill_rows)

    data = {"LIMIT_BAL": list(limit_bal)}
    for i in range(1, 7):
        data[f"BILL_AMT{i}"] = [r[i - 1] for r in bill_rows]

    # extra columns required by the full pipelines
    for c in [
        "SEX", "EDUCATION", "MARRIAGE", "AGE",
        "PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6",
        "PAY_AMT1", "PAY_AMT2", "PAY_AMT3",
        "PAY_AMT4", "PAY_AMT5", "PAY_AMT6"
    ]:
        data[c] = [0] * n

    return pd.DataFrame(data)


# --------------------------------------------------
# FEATURE CALCULATION TESTS
# --------------------------------------------------

def test_monthly_utilization_ratios():
    df = make_df(
        limit_bal=[1000, 2000],
        bill_rows=[
            [500, 250, 0, 100, 0, 50],
            [1000, 500, 0, 200, 0, 100],
        ]
    )

    out = add_utilization_features(df)

    # row 0: limit 1000
    assert out.loc[0, "utilization_1"] == pytest.approx(0.5)
    assert out.loc[0, "utilization_2"] == pytest.approx(0.25)
    assert out.loc[0, "utilization_3"] == pytest.approx(0.0)
    assert out.loc[0, "utilization_4"] == pytest.approx(0.1)
    assert out.loc[0, "utilization_5"] == pytest.approx(0.0)
    assert out.loc[0, "utilization_6"] == pytest.approx(0.05)

    # row 1: limit 2000
    assert out.loc[1, "utilization_1"] == pytest.approx(0.5)
    assert out.loc[1, "utilization_2"] == pytest.approx(0.25)
    assert out.loc[1, "utilization_6"] == pytest.approx(0.05)


def test_avg_max_min_utilization():
    df = make_df(
        limit_bal=[1000],
        bill_rows=[[100, 200, 300, 400, 500, 600]]
    )
    out = add_utilization_features(df)

    vals = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    assert out.loc[0, "avg_utilization"] == pytest.approx(sum(vals) / 6)
    assert out.loc[0, "max_utilization"] == pytest.approx(0.6)
    assert out.loc[0, "min_utilization"] == pytest.approx(0.1)


def test_zero_credit_limit_gives_zero_utilization():
    df = make_df(
        limit_bal=[0, 0],
        bill_rows=[[500] * 6, [500] * 6]
    )
    out = add_utilization_features(df)

    for col in UTILIZATION_ENGINEERED_FEATURES:
        assert out[col].tolist() == [0.0, 0.0]


def test_utilization_above_one_not_clipped():
    df = make_df(
        limit_bal=[100],
        bill_rows=[[500, 0, 0, 0, 0, 0]]
    )
    out = add_utilization_features(df)

    assert out.loc[0, "utilization_1"] == pytest.approx(5.0)
    assert out.loc[0, "max_utilization"] == pytest.approx(5.0)
    assert out.loc[0, "avg_utilization"] == pytest.approx(5.0 / 6)


def test_negative_bill_amount_preserved():
    df = make_df(
        limit_bal=[1000],
        bill_rows=[[-500, 0, 0, 0, 0, 0]]
    )
    out = add_utilization_features(df)

    assert out.loc[0, "utilization_1"] == pytest.approx(-0.5)
    assert out.loc[0, "min_utilization"] == pytest.approx(-0.5)
    assert out.loc[0, "avg_utilization"] == pytest.approx(-0.5 / 6)


def test_all_engineered_columns_present_and_originals_kept():
    df = make_df([1000], [[0] * 6])
    out = add_utilization_features(df)

    for col in UTILIZATION_ENGINEERED_FEATURES:
        assert col in out.columns
    for col in df.columns:
        assert col in out.columns


# --------------------------------------------------
# MISSING COLUMN HANDLING
# --------------------------------------------------

def test_missing_column_raises():
    df = make_df([1000], [[0] * 6]).drop(columns=["BILL_AMT3"])

    with pytest.raises(ValueError, match="BILL_AMT3"):
        add_utilization_features(df)


def test_missing_limit_bal_raises():
    df = make_df([1000], [[0] * 6]).drop(columns=["LIMIT_BAL"])

    with pytest.raises(ValueError, match="LIMIT_BAL"):
        add_utilization_features(df)


# --------------------------------------------------
# TARGET / INPUT SAFETY
# --------------------------------------------------

def test_target_column_not_used():
    df = make_df([1000], [[500, 0, 0, 0, 0, 0]])

    df_t1 = df.copy()
    df_t1["default payment next month"] = [1]
    df_t2 = df.copy()
    df_t2["default payment next month"] = [0]

    out1 = add_utilization_features(df_t1)
    out2 = add_utilization_features(df_t2)

    pd.testing.assert_series_equal(
        out1[UTILIZATION_ENGINEERED_FEATURES].iloc[0],
        out2[UTILIZATION_ENGINEERED_FEATURES].iloc[0],
        check_names=False
    )


def test_input_dataframe_not_modified():
    df = make_df([1000], [[500, 0, 0, 0, 0, 0]])
    original = df.copy()

    add_utilization_features(df)

    pd.testing.assert_frame_equal(df, original)


def test_no_nan_or_inf_generated():
    df = make_df(
        limit_bal=[0, 1000, 500],
        bill_rows=[
            [500, 500, 500, 500, 500, 500],
            [-200, 0, 300, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
        ]
    )
    out = add_utilization_features(df)

    util_cols = UTILIZATION_ENGINEERED_FEATURES
    assert not out[util_cols].isna().any().any()
    assert np.isfinite(out[util_cols].to_numpy(dtype=float)).all()


# --------------------------------------------------
# PIPELINE INTEGRATION
# --------------------------------------------------

def _full_df():
    return make_df(
        limit_bal=[1000, 2000, 500, 0],
        bill_rows=[
            [500, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
            [2000, 0, 0, 0, 0, 0],
            [100, 100, 100, 100, 100, 100],
        ]
    )


def test_tree_pipeline_includes_utilization_features():
    df = _full_df()
    prep = build_preprocessor("tree", "combined")
    X = prep.fit_transform(df)

    names = (
        prep
        .named_steps["encoding_scaling"]
        .get_feature_names_out()
    )

    for name in UTILIZATION_ENGINEERED_FEATURES:
        assert f"engineered__{name}" in names

    # 5 repayment + 9 utilization engineered columns
    engineered_count = sum(
        1 for n in names if n.startswith("engineered__")
    )
    assert engineered_count == 14
    assert X.shape[0] == 4
    assert X.ndim == 2


def test_linear_pipeline_includes_utilization_features():
    df = _full_df()
    prep = build_preprocessor("linear", "combined")
    X = prep.fit_transform(df)

    names = (
        prep
        .named_steps["encoding_scaling"]
        .get_feature_names_out()
    )

    for name in UTILIZATION_ENGINEERED_FEATURES:
        assert f"engineered__{name}" in names

    assert X.shape[0] == 4
    assert X.ndim == 2


def test_pipeline_output_has_no_nan_or_inf():
    df = _full_df()
    for prep in (
        build_preprocessor("tree", "combined"),
        build_preprocessor("linear", "combined")
    ):
        X = prep.fit_transform(df)
        assert np.isfinite(np.asarray(X, dtype=float)).all()


def test_pipeline_preserves_original_columns():
    df = _full_df()
    prep = build_preprocessor("tree", "combined").fit(df)
    names = (
        prep
        .named_steps["encoding_scaling"]
        .get_feature_names_out()
    )
    for col in [
        "LIMIT_BAL", "BILL_AMT1", "BILL_AMT2", "BILL_AMT3",
        "BILL_AMT4", "BILL_AMT5", "BILL_AMT6"
    ]:
        assert f"numerical__{col}" in names
