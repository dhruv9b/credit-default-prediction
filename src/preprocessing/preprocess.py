from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from src.preprocessing.feature_engineering import (
    add_repayment_features,
    add_utilization_features,
    REPAYMENT_ENGINEERED_FEATURES,
    UTILIZATION_ENGINEERED_FEATURES
)


MODEL_TYPES = ("linear", "tree")

FEATURE_SETS = (
    "original",
    "repayment",
    "utilization",
    "combined"
)


CATEGORICAL_FEATURES = [
    "SEX",
    "EDUCATION",
    "MARRIAGE"
]

REPAYMENT_FEATURES = [
    "PAY_0",
    "PAY_2",
    "PAY_3",
    "PAY_4",
    "PAY_5",
    "PAY_6"
]

NUMERICAL_FEATURES = [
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


def clean_categorical_features(X):
    X = X.copy()

    X["EDUCATION"] = X["EDUCATION"].replace({
        0: 4,
        5: 4,
        6: 4
    })

    X["MARRIAGE"] = X["MARRIAGE"].replace({
        0: 3
    })

    return X


def _feature_set_steps(feature_set):
    """
    Return (pipeline_steps, engineered_columns) for a feature set.

    Steps are FunctionTransformer entries inserted between cleaning
    and encoding/scaling, in a fixed order: repayment, then utilization.
    """
    steps = []
    engineered = []

    if feature_set in ("repayment", "combined"):
        steps.append((
            "feature_engineering",
            FunctionTransformer(add_repayment_features)
        ))
        engineered += REPAYMENT_ENGINEERED_FEATURES

    if feature_set in ("utilization", "combined"):
        steps.append((
            "utilization_engineering",
            FunctionTransformer(add_utilization_features)
        ))
        engineered += UTILIZATION_ENGINEERED_FEATURES

    return steps, engineered


def build_preprocessor(model_type="tree", feature_set="original"):
    """
    Build a fresh preprocessing pipeline.

    Parameters
    ----------
    model_type : {"linear", "tree"}
        "linear" scales numerical and engineered features;
        "tree" passes them through unchanged.
    feature_set : {"original", "repayment", "utilization", "combined"}
        original    : 29 transformed features
        repayment   : + 5 repayment features      -> 34
        utilization : + 9 utilization features   -> 38
        combined    : + 14 engineered features    -> 43

    Returns
    -------
    sklearn.pipeline.Pipeline
        A brand-new, independent pipeline instance on every call.
    """
    if model_type not in MODEL_TYPES:
        raise ValueError(
            f"model_type must be one of {MODEL_TYPES}, "
            f"got {model_type!r}"
        )
    if feature_set not in FEATURE_SETS:
        raise ValueError(
            f"feature_set must be one of {FEATURE_SETS}, "
            f"got {feature_set!r}"
        )

    fe_steps, engineered_columns = _feature_set_steps(feature_set)

    is_linear = model_type == "linear"

    transformers = [
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            CATEGORICAL_FEATURES
        ),
        (
            "numerical",
            StandardScaler() if is_linear else "passthrough",
            NUMERICAL_FEATURES
        ),
        (
            "repayment",
            "passthrough",
            REPAYMENT_FEATURES
        )
    ]

    if engineered_columns:
        transformers.append((
            "engineered",
            StandardScaler() if is_linear else "passthrough",
            engineered_columns
        ))

    steps = [
        (
            "cleaning",
            FunctionTransformer(clean_categorical_features)
        )
    ]
    steps += fe_steps
    steps.append((
        "encoding_scaling",
        ColumnTransformer(transformers=transformers)
    ))

    return Pipeline(steps)
