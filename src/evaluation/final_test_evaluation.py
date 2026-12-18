"""
Stage 14 — Final test-set evaluation (one-time).

Frozen model: XGBoost utilization-only
(models/xgboost_utilization_only.joblib), verified against
results/final_model_decision.json.

Frozen operating threshold: 0.18
Rule: predicted_default = probability >= 0.18
Probabilities: raw, uncalibrated.

This is the FIRST and ONLY test-set evaluation. The test set is
used solely for reporting — never for tuning, selection, or
further modeling decisions.

Outputs (new files only):
  results/final_test_evaluation.json
  results/final_test_evaluation_report.txt
  results/final_validation_vs_test_comparison.csv
  results/final_test_confusion_matrix.png
  results/final_test_roc_curve.png
  results/final_test_precision_recall_curve.png
  results/final_test_calibration_curve.png
"""

import sys
import json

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
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_curve,
    precision_recall_curve
)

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

THRESHOLD = 0.18
N_BINS = 10  # uniform-width bins, same as calibration experiment

SCENARIOS = {
    "conservative": {"fn_cost": 10000, "fp_cost": 2000},
    "balanced":     {"fn_cost": 20000, "fp_cost": 2000},
    "high_risk":    {"fn_cost": 40000, "fp_cost": 2000},
}


# --------------------------------------------------
# 1. VERIFY FREEZE RECORD vs ARTIFACT
# --------------------------------------------------

decision = json.loads(
    (PROJECT_ROOT / "results" / "final_model_decision.json")
    .read_text()
)


def main():
    model = joblib.load(MODEL_PATH)
    clf = model.named_steps["classifier"]
    cp = clf.get_params()
    freeze_hp = decision["model"]["hyperparameters"]
    mismatches = []
    for k, v in freeze_hp.items():
        if cp.get(k) != v:
            mismatches.append(f"{k}: freeze={v} artifact={cp.get(k)}")
    assert not mismatches, f"Freeze mismatch: {mismatches}"
    assert decision["operating_threshold"] == THRESHOLD
    n_features = len(
        model.named_steps["preprocessing"]
        .named_steps["encoding_scaling"]
        .get_feature_names_out()
    )
    assert n_features == 38
    print("Freeze audit PASSED: artifact matches "
          "final_model_decision.json")
    df = pd.read_excel(DATA_PATH, header=1)
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)
    y_val_v = y_val.values
    y_test_v = y_test.values
    print(f"Train={len(X_train)}  Val={len(X_val)}  "
          f"Test={len(X_test)}")
    print(f"Test class distribution: "
          f"neg={int((y_test_v == 0).sum())} "
          f"pos={int((y_test_v == 1).sum())} "
          f"prevalence={y_test_v.mean():.4f}")
    val_prob = model.predict_proba(X_val)[:, 1]
    test_prob = model.predict_proba(X_test)[:, 1]
    for name, p in [("val", val_prob), ("test", test_prob)]:
        assert np.isfinite(p).all()
        assert ((p >= 0) & (p <= 1)).all()
    def ece(y, prob, n_bins=N_BINS):
        """ECE with UNIFORM-WIDTH bins over [0,1] — same
        convention as probability_calibration.py."""
        bins = np.linspace(0, 1, n_bins + 1)
        bin_idx = np.clip(
            np.digitize(prob, bins) - 1, 0, n_bins - 1
        )
        val = 0.0
        for b in range(n_bins):
            mask = bin_idx == b
            if mask.sum() == 0:
                continue
            val += mask.mean() * abs(
                y[mask].mean() - prob[mask].mean()
            )
        return val
    def full_metrics(y, prob, t=THRESHOLD):
        pred = (prob >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(
            y, pred, labels=[0, 1]
        ).ravel()
        assert tn + fp + fn + tp == len(y)
        n = len(y)
        spec = tn / (tn + fp) if (tn + fp) else 0.0
        fpr = fp / (fp + tn) if (fp + tn) else 0.0
        fnr = fn / (fn + tp) if (fn + tp) else 0.0
        return {
            "n": int(n),
            "n_positive": int(y.sum()),
            "prevalence": float(y.mean()),
            "TN": int(tn), "FP": int(fp),
            "FN": int(fn), "TP": int(tp),
            "accuracy": accuracy_score(y, pred),
            "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred, zero_division=0),
            "f1": f1_score(y, pred, zero_division=0),
            "specificity": spec,
            "false_positive_rate": fpr,
            "false_negative_rate": fnr,
            "roc_auc": roc_auc_score(y, prob),
            "pr_auc": average_precision_score(y, prob),
            "brier": brier_score_loss(y, prob),
            "log_loss": log_loss(y, prob, labels=[0, 1]),
            "ece": ece(y, prob),
        }
    def cost_block(y, prob):
        pred = (prob >= THRESHOLD).astype(int)
        tn, fp, fn, tp = confusion_matrix(
            y, pred, labels=[0, 1]
        ).ravel()
        out = {}
        for scen, c in SCENARIOS.items():
            total = fn * c["fn_cost"] + fp * c["fp_cost"]
            out[f"cost_{scen}_INR"] = float(total)
            out[f"cost_{scen}_lakh"] = total / 100000
            out[f"cost_{scen}_per_obs"] = total / len(y)
        # baselines
        for name, p0 in [("all_default", np.ones(len(y), int)),
                         ("all_nondefault", np.zeros(len(y), int))]:
            tnb, fpb, fnb, tpb = confusion_matrix(
                y, p0, labels=[0, 1]
            ).ravel()
            for scen, c in SCENARIOS.items():
                out[f"{name}_cost_{scen}_INR"] = float(
                    fnb * c["fn_cost"] + fpb * c["fp_cost"]
                )
        return out
    val_m = full_metrics(y_val_v, val_prob)
    test_m = full_metrics(y_test_v, test_prob)
    val_cost = cost_block(y_val_v, val_prob)
    test_cost = cost_block(y_test_v, test_prob)
    cmp_rows = []
    for split, m, c in [("validation", val_m, val_cost),
                        ("test", test_m, test_cost)]:
        row = {"split": split, **{
            k: m[k] for k in [
                "n", "n_positive", "prevalence",
                "TN", "FP", "FN", "TP",
                "accuracy", "precision", "recall", "f1",
                "specificity", "false_positive_rate",
                "false_negative_rate", "roc_auc", "pr_auc",
                "brier", "log_loss", "ece",
            ]
        }}
        row.update({k: c[k] for k in c})
        cmp_rows.append(row)
    cmp_df = pd.DataFrame(cmp_rows)
    cmp_df.round(6).to_csv(
        PROJECT_ROOT / "results"
        / "final_validation_vs_test_comparison.csv",
        index=False
    )
    results_dir = PROJECT_ROOT / "results"
    cm = confusion_matrix(y_test_v, (test_prob >= THRESHOLD).astype(int),
                          labels=[0, 1])
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["pred 0", "pred 1"])
    ax.set_yticklabels(["true 0", "true 1"])
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    fontsize=16, fontweight="bold")
    ax.set_title(f"Test confusion matrix (threshold={THRESHOLD})")
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    fig.colorbar(im)
    plt.tight_layout()
    plt.savefig(results_dir / "final_test_confusion_matrix.png",
                dpi=150)
    plt.close()
    fpr, tpr, _ = roc_curve(y_test_v, test_prob)
    auc = roc_auc_score(y_test_v, test_prob)
    plt.figure(figsize=(7, 6))
    plt.plot(fpr, tpr, label=f"XGBoost (AUC={auc:.4f})")
    plt.plot([0, 1], [0, 1], "k--", label="Random")
    plt.xlabel("False positive rate"); plt.ylabel("True positive rate")
    plt.xlabel("False positive rate"); plt.ylabel("True positive rate")
    plt.title("Test ROC curve — frozen model")
    plt.legend(); plt.grid(alpha=0.3)
    plt.legend(); plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(results_dir / "final_test_roc_curve.png", dpi=150)
    plt.close()
    prec, rec, _ = precision_recall_curve(y_test_v, test_prob)
    ap = average_precision_score(y_test_v, test_prob)
    plt.figure(figsize=(7, 6))
    plt.plot(rec, prec, label=f"XGBoost (AP={ap:.4f})")
    plt.xlabel("Recall"); plt.ylabel("Precision")
    plt.xlabel("Recall"); plt.ylabel("Precision")
    plt.title("Test Precision-Recall curve — frozen model")
    plt.legend(); plt.grid(alpha=0.3)
    plt.legend(); plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(results_dir / "final_test_precision_recall_curve.png",
                dpi=150)
    plt.close()
    bins = np.linspace(0, 1, N_BINS + 1)
    bidx = np.clip(np.digitize(test_prob, bins) - 1, 0, N_BINS - 1)
    xs, ys, ns = [], [], []
    for b in range(N_BINS):
        mask = bidx == b
        n = int(mask.sum())
        ns.append(n)
        xs.append(float(test_prob[mask].mean()) if n else np.nan)
        ys.append(float(y_test_v[mask].mean()) if n else np.nan)
    plt.figure(figsize=(7, 7))
    plt.plot([0, 1], [0, 1], "k--", label="Perfect calibration")
    plt.plot(xs, ys, "o-", label="XGBoost (test)")
    for x, yv, n in zip(xs, ys, ns):
        if not np.isnan(x):
            plt.annotate(str(n), (x, yv), textcoords="offset points",
                         xytext=(4, 4), fontsize=8)
    plt.xlabel("Mean predicted probability")
    plt.ylabel("Observed fraction of positives")
    plt.title("Test calibration curve — frozen model "
              "(uniform-width bins, counts annotated)")
    plt.legend(); plt.grid(alpha=0.3)
    plt.legend(); plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(results_dir / "final_test_calibration_curve.png",
                dpi=150)
    plt.close()
    def clean(o):
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items()}
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        return o
    payload = {
        "stage": "14 — Final test-set evaluation (one-time)",
        "model": {
            "artifact": "models/xgboost_utilization_only.joblib",
            "algorithm": "XGBoost",
            "hyperparameters": freeze_hp,
            "feature_set": "utilization (38 transformed features)",
            "probabilities": "raw, uncalibrated",
            "freeze_record": "results/final_model_decision.json",
            "freeze_audit": "PASSED — all params match",
        },
        "operating_threshold": THRESHOLD,
        "classification_rule": "probability >= 0.18",
        "test_set": {
            "n": int(len(y_test_v)),
            "n_positive": int(y_test_v.sum()),
            "n_negative": int((y_test_v == 0).sum()),
            "prevalence": float(y_test_v.mean()),
        },
        "validation_set": {
            "n": int(len(y_val_v)),
            "n_positive": int(y_val_v.sum()),
            "prevalence": float(y_val_v.mean()),
        },
        "metrics": {"validation": val_m, "test": test_m},
        "costs_hypothetical_INR": {
            "scenarios": SCENARIOS,
            "validation": val_cost,
            "test": test_cost,
            "note": "Hypothetical assumptions — NOT measured bank "
                    "losses.",
        },
        "safeguards": {
            "test_used_for_tuning": False,
            "test_used_for_selection": False,
            "model_refit": False,
            "preprocessing_refit": False,
            "calibrator_fit": False,
            "threshold_modified": False,
        },
    }
    with open(results_dir / "final_test_evaluation.json", "w") as f:
        json.dump(clean(payload), f, indent=2)
    L = []
    L.append("=" * 78)
    L.append("STAGE 14 — FINAL TEST-SET EVALUATION (ONE-TIME)")
    L.append("=" * 78)
    L.append("")
    L.append("MODEL (frozen, verified against final_model_decision.json)")
    L.append(f"  artifact : models/xgboost_utilization_only.joblib")
    L.append(f"  algorithm: XGBoost  n={freeze_hp['n_estimators']} "
             f"lr={freeze_hp['learning_rate']} "
             f"depth={freeze_hp['max_depth']} "
             f"subsample={freeze_hp['subsample']} "
             f"colsample={freeze_hp['colsample_bytree']} "
             f"gamma={freeze_hp['gamma']} "
             f"reg_alpha={freeze_hp['reg_alpha']} "
             f"reg_lambda={freeze_hp['reg_lambda']}")
    L.append(f"  features : utilization-only, 38 transformed")
    L.append(f"  probs    : raw, uncalibrated")
    L.append(f"  threshold: {THRESHOLD}  "
             "rule: probability >= threshold")
    L.append("")
    L.append(f"TEST SET: n={test_m['n']}  pos={test_m['n_positive']} "
             f"({test_m['prevalence']:.2%})")
    L.append(f"VAL  SET: n={val_m['n']}  pos={val_m['n_positive']} "
             f"({val_m['prevalence']:.2%})")
    L.append("")
    L.append("=" * 78)
    L.append("METRICS @ threshold=0.18")
    L.append("=" * 78)
    keys = ["accuracy", "precision", "recall", "f1", "specificity",
            "false_positive_rate", "false_negative_rate",
            "roc_auc", "pr_auc", "brier", "log_loss", "ece"]
    L.append(f"{'metric':28s} {'validation':>12s} {'test':>12s}")
    L.append("-" * 56)
    for k in keys:
        L.append(f"{k:28s} {val_m[k]:12.4f} {test_m[k]:12.4f}")
    L.append("")
    L.append("Confusion matrices (TN/FP/FN/TP):")
    L.append(f"  validation: {val_m['TN']}/{val_m['FP']}/"
             f"{val_m['FN']}/{val_m['TP']}")
    L.append(f"  test     : {test_m['TN']}/{test_m['FP']}/"
             f"{test_m['FN']}/{test_m['TP']}")
    L.append("")
    L.append("=" * 78)
    L.append("FINANCIAL COSTS (HYPOTHETICAL INR — not bank losses)")
    L.append("=" * 78)
    for scen in SCENARIOS:
        L.append(
            f"  {scen:13s} val={val_cost[f'cost_{scen}_INR']:>12,.0f} "
            f"test={test_cost[f'cost_{scen}_INR']:>12,.0f} "
            f"({test_cost[f'cost_{scen}_lakh']:.2f} lakh, "
            f"{test_cost[f'cost_{scen}_per_obs']:.2f}/obs)"
        )
    L.append("")
    L.append("Baselines on test (hypothetical):")
    for scen in SCENARIOS:
        L.append(
            f"  {scen:13s} all_default="
            f"{test_cost[f'all_default_cost_{scen}_INR']:>12,.0f} "
            f"all_nondefault="
            f"{test_cost[f'all_nondefault_cost_{scen}_INR']:>12,.0f}"
        )
    L.append("")
    L.append("=" * 78)
    L.append("VALIDATION vs TEST — DESCRIPTIVE COMPARISON")
    L.append("=" * 78)
    L.append("  ROC-AUC : val {:.4f} -> test {:.4f} ({:+.4f})".format(
        val_m["roc_auc"], test_m["roc_auc"],
        test_m["roc_auc"] - val_m["roc_auc"]))
    L.append("  PR-AUC  : val {:.4f} -> test {:.4f} ({:+.4f})".format(
        val_m["pr_auc"], test_m["pr_auc"],
        test_m["pr_auc"] - val_m["pr_auc"]))
    L.append("  F1@0.18: val {:.4f} -> test {:.4f} ({:+.4f})".format(
        val_m["f1"], test_m["f1"], test_m["f1"] - val_m["f1"]))
    L.append("  ECE     : val {:.4f} -> test {:.4f}".format(
        val_m["ece"], test_m["ece"]))
    L.append("")
    L.append("LIMITATIONS")
    L.append("  - Single 4,500-obs test split; metrics have "
             "sampling noise (~±0.01-0.02 on AUC).")
    L.append("  - Cost figures are hypothetical flat INR "
             "amounts, not measured losses.")
    L.append("  - Threshold 0.18 was frozen on OOF data; test "
             "results confirm but do not re-tune it.")
    L.append("  - Test results were NOT used for any modeling "
             "decision and must not trigger re-selection.")
    L.append("")
    L.append("SAFEGUARD CONFIRMATION")
    L.append("  - Test set accessed exactly once, for reporting.")
    L.append("  - No retraining, no preprocessing/calibrator fit,")
    L.append("    no threshold or hyperparameter change.")
    L.append("  - All artifacts and prior results untouched.")
    report_text = "\n".join(L)
    (results_dir / "final_test_evaluation_report.txt").write_text(
        report_text, encoding="utf-8"
    )
    print(report_text)
    print("\nSaved:")
    for f in [
        "final_test_evaluation.json",
        "final_test_evaluation_report.txt",
        "final_validation_vs_test_comparison.csv",
        "final_test_confusion_matrix.png",
        "final_test_roc_curve.png",
        "final_test_precision_recall_curve.png",
        "final_test_calibration_curve.png",
    ]:
        print(" - results/" + f)


if __name__ == "__main__":
    main()
