"""
SHAP global explainability — Part 1.

Selected model: XGBoost utilization-only pipeline
(models/xgboost_utilization_only.joblib, 38 transformed features).

- TreeExplainer on the fitted XGBoost booster.
- Background/reference: 100-row sample of transformed X_train.
- Explanation sample: 1,000-row sample of transformed X_val.
- SHAP values are computed on the RAW MARGIN (log-odds) scale and
  reported for the POSITIVE class (default = 1).
- The saved artifact's own fitted preprocessing is reused so the
  feature order/names match the model exactly; the test set is
  never loaded.

Outputs (new files only):
  results/shap_global_importance.csv
  results/shap_global_bar.png
  results/shap_global_beeswarm.png
"""

import sys

import numpy as np
import pandas as pd
import joblib

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap

from src.preprocessing.split_data import split_data


# --------------------------------------------------
# PATHS / CONFIG
# --------------------------------------------------

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "default of credit card clients.xls"
)

MODEL_PATH = (
    PROJECT_ROOT / "models" / "xgboost_utilization_only.joblib"
)

N_BACKGROUND = 100
N_EXPLAIN = 1000
RANDOM_STATE = 42


def main():
    df = pd.read_excel(DATA_PATH, header=1)
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)
    model = joblib.load(MODEL_PATH)
    preprocessor = model.named_steps["preprocessing"]
    classifier = model.named_steps["classifier"]
    booster = classifier.get_booster()
    feature_names = (
        preprocessor
        .named_steps["encoding_scaling"]
        .get_feature_names_out()
    )
    X_train_t = preprocessor.transform(X_train)
    X_val_t = preprocessor.transform(X_val)
    assert X_train_t.shape[1] == len(feature_names) == 38
    bg_idx = np.random.RandomState(RANDOM_STATE).choice(
        len(X_train_t), size=N_BACKGROUND, replace=False
    )
    X_background = X_train_t[bg_idx]
    exp_idx = np.random.RandomState(RANDOM_STATE).choice(
        len(X_val_t), size=N_EXPLAIN, replace=False
    )
    X_explain = X_val_t[exp_idx]
    y_explain = y_val.iloc[exp_idx].values
    print(f"Background: {X_background.shape}, "
          f"Explanation: {X_explain.shape}")
    explainer = shap.TreeExplainer(booster)
    print("Expected value(s):", explainer.expected_value)
    raw = explainer.shap_values(X_explain)
    if hasattr(raw, "values"):
        sv = np.asarray(raw.values)
    elif isinstance(raw, (list, tuple)):
        sv = np.asarray(raw[1])
    else:
        sv = np.asarray(raw)
    if sv.ndim == 3:
        # (n_samples, n_features, n_classes) -> positive class
        sv = sv[:, :, 1]
    assert sv.shape == (N_EXPLAIN, len(feature_names)), sv.shape
    ev = np.asarray(explainer.expected_value).ravel()
    base = float(ev[-1]) if ev.size > 1 else float(ev[0])
    p_explain = classifier.predict_proba(X_explain)[:, 1]
    margin_true = np.log(
        np.clip(p_explain, 1e-9, 1 - 1e-9)
        / (1 - np.clip(p_explain, 1e-9, 1 - 1e-9))
    )
    margin_recon = base + sv.sum(axis=1)
    print("Margin-space check — mean |recon - true margin|:",
          float(np.abs(margin_recon - margin_true).mean()))
    importance = pd.DataFrame({
        "feature": feature_names,
        "mean_abs_shap": np.abs(sv).mean(axis=0),
        "mean_shap": sv.mean(axis=0),
        "std_shap": sv.std(axis=0),
    })
    importance = importance.sort_values(
        "mean_abs_shap", ascending=False
    ).reset_index(drop=True)
    importance.insert(0, "rank", importance.index + 1)
    print("\nTop 15 features by mean |SHAP| (margin/log-odds):")
    print(importance.head(15).round(5).to_string(index=False))
    results_dir = PROJECT_ROOT / "results"
    importance.to_csv(
        results_dir / "shap_global_importance.csv", index=False
    )
    top = importance.head(20).iloc[::-1]
    plt.figure(figsize=(9, 8))
    plt.barh(top["feature"], top["mean_abs_shap"], color="steelblue")
    plt.xlabel("Mean |SHAP value| (margin / log-odds)")
    plt.title("XGBoost Global Feature Importance (SHAP)")
    plt.tight_layout()
    plt.savefig(results_dir / "shap_global_bar.png", dpi=150)
    plt.close()
    plt.figure(figsize=(10, 10))
    shap.summary_plot(
        sv, X_explain, feature_names=feature_names,
        show=False, max_display=38
    )
    plt.tight_layout()
    plt.savefig(results_dir / "shap_global_beeswarm.png", dpi=150)
    plt.close()
    print("\nSaved:")
    print(" - results/shap_global_importance.csv")
    print(" - results/shap_global_bar.png")
    print(" - results/shap_global_beeswarm.png")


if __name__ == "__main__":
    main()
