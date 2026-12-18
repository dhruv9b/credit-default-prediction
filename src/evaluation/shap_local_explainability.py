"""
SHAP local explainability — Part 2.

Explains three individual VALIDATION customers with the selected
XGBoost utilization-only model:

  - high_risk    : highest predicted default probability
  - low_risk     : lowest predicted default probability
  - borderline   : predicted probability closest to 0.5
                   (the default decision boundary used in all
                   threshold analyses; no new threshold is fit)

Uses the same TreeExplainer configuration as Part 1:
raw margin / log-odds space, positive class (default = 1).
The test set is never loaded. No retraining.

Outputs (new files only):
  results/shap_local_customer_summary.csv
  results/shap_local_high_risk.png
  results/shap_local_low_risk.png
  results/shap_local_borderline.png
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

BORDERLINE_THRESHOLD = 0.5  # default decision boundary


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
    X_val_t = preprocessor.transform(X_val)
    val_probs = classifier.predict_proba(X_val_t)[:, 1]
    assert len(feature_names) == 38
    high_idx = int(np.argmax(val_probs))
    low_idx = int(np.argmin(val_probs))
    border_idx = int(np.argmin(np.abs(val_probs - BORDERLINE_THRESHOLD)))
    selections = {
        "high_risk": high_idx,
        "low_risk": low_idx,
        "borderline": border_idx,
    }
    print("Customer selection (validation rows):")
    for cat, i in selections.items():
        print(
            f"  {cat:10s} row_index={X_val.index[i]:>6} "
            f"pred_prob={val_probs[i]:.4f} "
            f"actual={y_val.iloc[i]}"
        )
    explainer = shap.TreeExplainer(booster)
    sv_all = explainer.shap_values(X_val_t[list(selections.values())])
    if hasattr(sv_all, "values"):
        sv_all = np.asarray(sv_all.values)
    elif isinstance(sv_all, (list, tuple)):
        sv_all = np.asarray(sv_all[1])
    else:
        sv_all = np.asarray(sv_all)
    if sv_all.ndim == 3:
        sv_all = sv_all[:, :, 1]
    assert sv_all.shape == (3, len(feature_names)), sv_all.shape
    ev = np.asarray(explainer.expected_value).ravel()
    base_value = float(ev[-1]) if ev.size > 1 else float(ev[0])
    EPS = 1e-9
    summary_rows = []
    explanations = {}
    for row_i, (cat, idx) in enumerate(selections.items()):

        sv = sv_all[row_i]
        x_row = X_val_t[idx]
        p = float(val_probs[idx])
        margin_true = float(
            np.log(np.clip(p, EPS, 1 - EPS)
                   / (1 - np.clip(p, EPS, 1 - EPS)))
        )
        margin_recon = base_value + sv.sum()
        recon_err = abs(margin_recon - margin_true)

        summary_rows.append({
            "row_index": int(X_val.index[idx]),
            "category": cat,
            "predicted_prob": round(p, 6),
            "actual_target": int(y_val.iloc[idx]),
            "base_value_margin": round(base_value, 6),
            "raw_margin": round(margin_true, 6),
            "reconstructed_margin": round(margin_recon, 6),
            "reconstruction_error": f"{recon_err:.2e}",
        })

        explanations[cat] = {
            "idx": idx,
            "sv": sv,
            "x_row": x_row,
            "p": p,
            "margin": margin_true,
            "recon_err": recon_err,
        }

        print(
            f"\n{cat}: p={p:.4f} margin={margin_true:.4f} "
            f"recon={margin_recon:.4f} err={recon_err:.2e}"
        )

        order = np.argsort(-sv)
        print("  Top + contributions:")
        for j in order[:5]:
            print(f"    {feature_names[j]:35s} {sv[j]:+.4f}")
        print("  Top - contributions:")
        for j in order[-5:][::-1]:
            print(f"    {feature_names[j]:35s} {sv[j]:+.4f}")
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(
        PROJECT_ROOT / "results" / "shap_local_customer_summary.csv",
        index=False
    )
    results_dir = PROJECT_ROOT / "results"
    for cat, info in explanations.items():

        exp = shap.Explanation(
            values=info["sv"],
            base_values=base_value,
            data=info["x_row"],
            feature_names=feature_names,
        )

        plt.figure(figsize=(10, 7))
        shap.plots.waterfall(
            exp, show=False, max_display=15
        )
        plt.title(
            f"SHAP waterfall — {cat} "
            f"(row {int(X_val.index[info['idx']])}, "
            f"p={info['p']:.3f})\n"
            "Units: raw margin / log-odds "
            "(NOT probability contributions)"
        )
        plt.tight_layout()
        plt.savefig(results_dir / f"shap_local_{cat}.png", dpi=150)
        plt.close()
    print("\nSaved:")
    print(" - results/shap_local_customer_summary.csv")
    for cat in explanations:
        print(f" - results/shap_local_{cat}.png")


if __name__ == "__main__":
    main()
