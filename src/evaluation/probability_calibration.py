"""
Probability calibration experiment for the selected XGBoost model.

Compares on the existing validation split:
  - raw (uncalibrated) probabilities
  - sigmoid / Platt-style calibration (logistic on log-odds of OOF)
  - isotonic regression calibration

Calibrators are fit ONLY on averaged OOF predictions over the 21,000
training observations + y_train. Validation is used for evaluation
only. The test set is never loaded.

Outputs (new files only):
  results/calibration_metrics.csv
  results/calibration_curve_data.csv
  results/calibration_threshold_metrics.csv
  results/calibration_curve.png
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

from xgboost import XGBClassifier
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import (
    brier_score_loss,
    log_loss,
    roc_auc_score,
    average_precision_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from src.preprocessing.split_data import split_data
from src.preprocessing.preprocess import build_preprocessor


# --------------------------------------------------
# PATHS / CONFIG
# --------------------------------------------------

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "default of credit card clients.xls"
)

REFERENCE_MODEL = (
    PROJECT_ROOT / "models" / "xgboost_utilization_only.joblib"
)

OOF_PATH = PROJECT_ROOT / "results" / "repeated_oof_predictions.csv"

EPS = 1e-6  # clip for log-odds stability
N_BINS = 10  # uniform-width bins over [0, 1]
THRESHOLDS = [0.5, 0.30, 0.25]


def main():
    artifact = joblib.load(REFERENCE_MODEL)
    clf_params = artifact.named_steps["classifier"].get_params()
    expected = {
        "objective": "binary:logistic",
        "n_estimators": 300,
        "learning_rate": 0.03,
        "max_depth": 4,
        "min_child_weight": 1,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "gamma": 0.5,
        "reg_alpha": 1,
        "reg_lambda": 10,
    }
    for k, v in expected.items():
        assert clf_params[k] == v, f"artifact param {k}={clf_params[k]} != {v}"
    feature_names = (
        artifact
        .named_steps["preprocessing"]
        .named_steps["encoding_scaling"]
        .get_feature_names_out()
    )
    n_engineered = sum(1 for n in feature_names if n.startswith("engineered__"))
    assert n_engineered == 9, f"expected 9 utilization features, got {n_engineered}"
    print("Artifact verified: utilization-only XGBoost, 38 features")
    df = pd.read_excel(DATA_PATH, header=1)
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)
    assert len(X_train) == 21000 and len(X_val) == 4500
    oof = pd.read_csv(OOF_PATH, dtype={"repeat_seed": str})
    oof_avg = oof[
        (oof["repeat_seed"] == "avg") & (oof["model"] == "XGBoost")
    ].copy()
    assert len(oof_avg) == 21000, f"expected 21000 avg OOF rows, got {len(oof_avg)}"
    assert oof_avg["row_index"].is_unique
    oof_avg = oof_avg.set_index("row_index").loc[X_train.index]
    assert (oof_avg["y"].values == y_train.values).all(), \
        "OOF labels do not match y_train"
    oof_prob = oof_avg["oof_prob"].values.astype(float)
    assert np.isfinite(oof_prob).all()
    assert ((oof_prob >= 0) & (oof_prob <= 1)).all()
    print("OOF calibration data verified: 21,000 rows, aligned, valid")
    base_model = Pipeline([
        ("preprocessing", build_preprocessor("tree", "utilization")),
        ("classifier", XGBClassifier(**clf_params))
    ])
    print("\nFitting fresh XGBoost on 21,000 training observations...")
    base_model.fit(X_train, y_train)
    val_prob_raw = base_model.predict_proba(X_val)[:, 1]
    assert np.isfinite(val_prob_raw).all()
    assert ((val_prob_raw >= 0) & (val_prob_raw <= 1)).all()
    def logit(p):
        p = np.clip(p, EPS, 1 - EPS)
        return np.log(p / (1 - p))
    sigmoid_calibrator = LogisticRegression()
    sigmoid_calibrator.fit(
        logit(oof_prob).reshape(-1, 1), y_train.values
    )
    val_prob_sigmoid = sigmoid_calibrator.predict_proba(
        logit(val_prob_raw).reshape(-1, 1)
    )[:, 1]
    isotonic_calibrator = IsotonicRegression(out_of_bounds="clip")
    isotonic_calibrator.fit(oof_prob, y_train.values)
    val_prob_isotonic = isotonic_calibrator.predict(val_prob_raw)
    for name, p in [
        ("sigmoid", val_prob_sigmoid),
        ("isotonic", val_prob_isotonic),
    ]:
        assert np.isfinite(p).all()
        assert ((p >= 0) & (p <= 1)).all(), f"{name} probs out of range"
    print("Calibrators fitted on OOF data only")
    def ece(y, prob, n_bins=N_BINS):
        """
        Expected Calibration Error with UNIFORM-WIDTH bins
        over [0, 1]: bin i covers [i/n, (i+1)/n).
        ECE = sum_b (n_b / N) * |acc_b - conf_b|
        """
        bins = np.linspace(0, 1, n_bins + 1)
        bin_idx = np.clip(
            np.digitize(prob, bins) - 1, 0, n_bins - 1
        )
        ece_val = 0.0
        for b in range(n_bins):
            mask = bin_idx == b
            if mask.sum() == 0:
                continue
            conf = prob[mask].mean()
            acc = y[mask].mean()
            ece_val += mask.mean() * abs(acc - conf)
        return ece_val
    def calibration_curve_data(y, prob, n_bins=N_BINS):
        """10 uniform-width bins; returns bin stats + counts."""
        bins = np.linspace(0, 1, n_bins + 1)
        bin_idx = np.clip(np.digitize(prob, bins) - 1, 0, n_bins - 1)
        rows = []
        for b in range(n_bins):
            mask = bin_idx == b
            n = int(mask.sum())
            rows.append({
                "bin": b,
                "bin_lower": bins[b],
                "bin_upper": bins[b + 1],
                "n": n,
                "mean_pred": float(prob[mask].mean()) if n else np.nan,
                "frac_positive": float(y[mask].mean()) if n else np.nan,
            })
        return pd.DataFrame(rows)
    def prob_quality(y, prob):
        return {
            "brier": brier_score_loss(y, prob),
            "log_loss": log_loss(y, prob, labels=[0, 1]),
            "ece": ece(y, prob),
            "roc_auc": roc_auc_score(y, prob),
            "pr_auc": average_precision_score(y, prob),
        }
    def threshold_metrics(y, prob, t):
        pred = (prob >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
        return {
            "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred, zero_division=0),
            "f1": f1_score(y, pred, zero_division=0),
            "accuracy": accuracy_score(y, pred),
            "TN": tn, "FP": fp, "FN": fn, "TP": tp,
        }
    METHODS = {
        "raw": val_prob_raw,
        "sigmoid": val_prob_sigmoid,
        "isotonic": val_prob_isotonic,
    }
    quality_rows = []
    for name, prob in METHODS.items():
        m = prob_quality(y_val.values, prob)
        quality_rows.append({"method": name, **m})
    quality_df = pd.DataFrame(quality_rows).round(6)
    print("\n" + "=" * 70)
    print("PROBABILITY QUALITY (validation)")
    print("=" * 70)
    print(quality_df.to_string(index=False))
    thresh_rows = []
    for name, prob in METHODS.items():
        for t in THRESHOLDS:
            m = threshold_metrics(y_val.values, prob, t)
            thresh_rows.append({
                "method": name,
                "threshold": t,
                **{k: v for k, v in m.items()},
            })
    thresh_df = pd.DataFrame(thresh_rows).round(6)
    print("\n" + "=" * 90)
    print("THRESHOLD METRICS (validation)")
    print("=" * 90)
    print(thresh_df.to_string(index=False))
    curve_frames = []
    for name, prob in METHODS.items():
        cdf = calibration_curve_data(y_val.values, prob)
        cdf.insert(0, "method", name)
        curve_frames.append(cdf)
    curve_df = pd.concat(curve_frames, ignore_index=True)
    print("\nCalibration curve bins (uniform-width, 10 bins):")
    print(curve_df.round(4).to_string(index=False))
    plt.figure(figsize=(8, 8))
    colors = {"raw": "tab:blue", "sigmoid": "tab:orange",
              "isotonic": "tab:green"}
    for name, prob in METHODS.items():
        cdf = calibration_curve_data(y_val.values, prob)
        plt.plot(
            cdf["mean_pred"], cdf["frac_positive"],
            marker="o", label=f"{name} (n/bin shown)",
            color=colors[name], linewidth=2
        )
        for _, r in cdf.iterrows():
            if not np.isnan(r["mean_pred"]):
                plt.annotate(
                    f"{int(r['n'])}",
                    (r["mean_pred"], r["frac_positive"]),
                    textcoords="offset points",
                    xytext=(4, 4), fontsize=7, color=colors[name]
                )
    plt.plot([0, 1], [0, 1], "k--", label="Perfect calibration")
    plt.xlabel("Mean predicted probability")
    plt.ylabel("Observed fraction of positives")
    plt.title("Calibration curves — XGBoost on validation "
              "(numbers = observations per bin)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(PROJECT_ROOT / "results" / "calibration_curve.png",
                dpi=150)
    plt.close()
    results_dir = PROJECT_ROOT / "results"
    quality_df.to_csv(results_dir / "calibration_metrics.csv", index=False)
    curve_df.round(6).to_csv(
        results_dir / "calibration_curve_data.csv", index=False
    )
    thresh_df.to_csv(
        results_dir / "calibration_threshold_metrics.csv", index=False
    )
    print("\nSaved:")
    print(" - results/calibration_metrics.csv")
    print(" - results/calibration_curve_data.csv")
    print(" - results/calibration_threshold_metrics.csv")
    print(" - results/calibration_curve.png")


if __name__ == "__main__":
    main()
