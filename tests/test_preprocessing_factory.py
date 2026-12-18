import numpy as np
import pandas as pd
import pytest

from sklearn.preprocessing import StandardScaler

from src.preprocessing.preprocess import (
    build_preprocessor,
    FEATURE_SETS,
    MODEL_TYPES
)


# --------------------------------------------------
# SYNTHETIC DATA
# Covers every category level so OneHotEncoder output
# counts are deterministic.
# --------------------------------------------------

def make_df():
    # SEX {1,2}, EDUCATION {1,2,3,4}, MARRIAGE {1,2,3}
    cats = [
        (1, 1, 1), (2, 2, 2), (1, 3, 3), (2, 4, 1),
        (1, 2, 2), (2, 3, 3), (1, 4, 1), (2, 1, 2),
    ]
    n = len(cats)
    data = {
        "SEX": [c[0] for c in cats],
        "EDUCATION": [c[1] for c in cats],
        "MARRIAGE": [c[2] for c in cats],
        "LIMIT_BAL": [10000 + i * 1000 for i in range(n)],
        "AGE": [25 + i for i in range(n)],
    }
    for i in range(1, 7):
        data[f"BILL_AMT{i}"] = [1000 * (i + j) for j in range(n)]
        data[f"PAY_AMT{i}"] = [500 * i for _ in range(n)]
    for c in ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]:
        data[c] = [j % 4 - 1 for j in range(n)]  # -1..2
    return pd.DataFrame(data)


EXPECTED_FEATURE_COUNTS = {
    "original": 29,
    "repayment": 34,
    "utilization": 38,
    "combined": 43,
}


# --------------------------------------------------
# INDEPENDENCE
# --------------------------------------------------

def test_two_calls_return_different_objects():
    p1 = build_preprocessor("tree", "combined")
    p2 = build_preprocessor("tree", "combined")

    assert p1 is not p2
    assert p1.named_steps["encoding_scaling"] is not (
        p2.named_steps["encoding_scaling"]
    )


def test_pipelines_are_independent_after_fit():
    df = make_df()

    p1 = build_preprocessor("tree", "combined")
    p2 = build_preprocessor("tree", "combined")

    p1.fit(df)

    # p2 remains unfitted and can fit independently
    out2 = p2.fit_transform(df)
    out1 = p1.transform(df)

    assert out1.shape == out2.shape
    np.testing.assert_allclose(out1, out2)


def test_invalid_arguments_raise():
    with pytest.raises(ValueError):
        build_preprocessor("bogus", "original")
    with pytest.raises(ValueError):
        build_preprocessor("tree", "bogus")


# --------------------------------------------------
# FEATURE SETS / MODEL TYPES
# --------------------------------------------------

@pytest.mark.parametrize("feature_set", FEATURE_SETS)
@pytest.mark.parametrize("model_type", MODEL_TYPES)
def test_feature_counts(model_type, feature_set):
    prep = build_preprocessor(model_type, feature_set)
    df = make_df()

    prep.fit(df)
    names = (
        prep
        .named_steps["encoding_scaling"]
        .get_feature_names_out()
    )

    assert len(names) == EXPECTED_FEATURE_COUNTS[feature_set]


@pytest.mark.parametrize("feature_set", FEATURE_SETS)
def test_feature_set_controls_engineering_steps(feature_set):
    prep = build_preprocessor("tree", feature_set)
    step_names = list(prep.named_steps.keys())

    assert step_names[0] == "cleaning"
    assert step_names[-1] == "encoding_scaling"

    has_repayment = "feature_engineering" in step_names
    has_utilization = "utilization_engineering" in step_names

    assert has_repayment == (feature_set in ("repayment", "combined"))
    assert has_utilization == (
        feature_set in ("utilization", "combined")
    )


def test_original_feature_set_has_no_engineered_columns():
    prep = build_preprocessor("tree", "original")
    prep.fit(make_df())

    names = (
        prep
        .named_steps["encoding_scaling"]
        .get_feature_names_out()
    )
    assert not any(n.startswith("engineered__") for n in names)


def test_linear_scales_numerical_and_engineered():
    prep = build_preprocessor("linear", "combined")
    prep.fit(make_df())

    ct = prep.named_steps["encoding_scaling"]
    assert isinstance(
        ct.named_transformers_["numerical"], StandardScaler
    )
    assert isinstance(
        ct.named_transformers_["engineered"], StandardScaler
    )


def test_tree_passes_numerical_and_engineered_through():
    prep = build_preprocessor("tree", "combined")
    prep.fit(make_df())

    ct = prep.named_steps["encoding_scaling"]
    # passthrough transformers are fitted as identity
    # FunctionTransformers, not scalers
    for name in ("numerical", "engineered", "repayment"):
        assert not isinstance(
            ct.named_transformers_[name], StandardScaler
        )


# --------------------------------------------------
# OUTPUT QUALITY / CONSISTENCY
# --------------------------------------------------

@pytest.mark.parametrize("model_type", MODEL_TYPES)
@pytest.mark.parametrize("feature_set", FEATURE_SETS)
def test_no_nan_or_inf_in_output(model_type, feature_set):
    prep = build_preprocessor(model_type, feature_set)
    X = prep.fit_transform(make_df())

    arr = np.asarray(X, dtype=float)
    assert np.isfinite(arr).all()


def test_fit_transform_then_transform_consistent():
    df = make_df()
    prep = build_preprocessor("tree", "combined")

    X_train = prep.fit_transform(df.iloc[:4])
    X_val = prep.transform(df.iloc[4:])

    assert X_train.shape[1] == X_val.shape[1]
    assert np.isfinite(np.asarray(X_val, dtype=float)).all()


def test_repeated_calls_produce_equivalent_results():
    df = make_df()

    p1 = build_preprocessor("linear", "combined")
    p2 = build_preprocessor("linear", "combined")

    out1 = p1.fit_transform(df)
    out2 = p2.fit_transform(df)

    np.testing.assert_allclose(out1, out2)


def test_cleaning_still_applied_in_all_feature_sets():
    df = make_df()
    # inject rare categories that cleaning must remap
    df.loc[0, "EDUCATION"] = 0
    df.loc[1, "MARRIAGE"] = 0

    for feature_set in FEATURE_SETS:
        prep = build_preprocessor("tree", feature_set)
        cleaned = prep.named_steps["cleaning"].transform(df)

        assert set(cleaned["EDUCATION"]) <= {1, 2, 3, 4}
        assert set(cleaned["MARRIAGE"]) <= {1, 2, 3}
        assert 0 not in set(cleaned["EDUCATION"])
        assert 0 not in set(cleaned["MARRIAGE"])
