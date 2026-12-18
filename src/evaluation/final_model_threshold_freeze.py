"""
Stage 13.2 — Final model and operating threshold freeze.

Final candidate: XGBoost, utilization-only feature set (38
transformed features), verified hyperparameters, RAW
uncalibrated probabilities.

Threshold comparison on AVERAGED OOF predictions (21,000
training observations) at: 0.50, 0.30, 0.18, 0.10, 0.05.

  - Confusion counts, accuracy, precision, recall, F1 per
    threshold.
  - ROC-AUC / PR-AUC reported once (threshold-independent).
  - All three hypothetical financial cost scenarios.
  - Validation metrics included DESCRIPTIVELY ONLY (previously
    observed behaviour); validation cost is NOT used for
    selection.

Outputs (new files only):
  results/final_model_decision.json
  results/final_model_decision_report.txt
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

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
    average_precision_score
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

OOF_PATH = (
    PROJECT_ROOT / "results" / "repeated_oof_predictions.csv"
)


def main():
    CANDIDATE_THRESHOLDS = [0.50, 0.30, 0.18, 0.10, 0.05]
    SCENARIOS = {
        "conservative": {"fn_cost": 10000, "fp_cost": 2000},
        "balanced":     {"fn_cost": 20000, "fp_cost": 2000},
        "high_risk":    {"fn_cost": 40000, "fp_cost": 2000},
    }
    SELECTED_THRESHOLD = 0.18  # conservative-scenario OOF optimum
    df = pd.read_excel(DATA_PATH, header=1)
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)
    y_train_v = y_train.values
    y_val_v = y_val.values
    assert len(X_train) == 21000 and len(X_val) == 4500
    model = joblib.load(MODEL_PATH)
    clf_params = model.named_steps["classifier"].get_params()
    feature_names = (
        model.named_steps["preprocessing"]
        .named_steps["encoding_scaling"]
        .get_feature_names_out()
    )
    assert len(feature_names) == 38
    oof = pd.read_csv(OOF_PATH, dtype={"repeat_seed": str})
    oof_avg = oof[
        (oof["repeat_seed"] == "avg") & (oof["model"] == "XGBoost")
    ].copy()
    assert len(oof_avg) == 21000
    oof_avg = oof_avg.set_index("row_index").loc[X_train.index]
    assert (oof_avg["y"].values == y_train_v).all()
    oof_prob = oof_avg["oof_prob"].values.astype(float)
    assert np.isfinite(oof_prob).all()
    assert ((oof_prob >= 0) & (oof_prob <= 1)).all()
    val_prob = model.predict_proba(X_val)[:, 1]
    assert np.isfinite(val_prob).all()
    oof_roc = roc_auc_score(y_train_v, oof_prob)
    oof_pr = average_precision_score(y_train_v, oof_prob)
    val_roc = roc_auc_score(y_val_v, val_prob)
    val_pr = average_precision_score(y_val_v, val_prob)
    def eval_block(y, prob, t, fn_cost, fp_cost):
        pred = (prob >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(
            y, pred, labels=[0, 1]
        ).ravel()
        assert tn + fp + fn + tp == len(y)
        cost = fn * fn_cost + fp * fp_cost
        return {
            "TN": int(tn), "FP": int(fp),
            "FN": int(fn), "TP": int(tp),
            "accuracy": accuracy_score(y, pred),
            "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred, zero_division=0),
            "f1": f1_score(y, pred, zero_division=0),
            "total_cost": float(cost),
            "cost_per_customer": cost / len(y),
        }
    rows = []
    for t in CANDIDATE_THRESHOLDS:
        row = {"threshold": t}
        oof_m = eval_block(y_train_v, oof_prob, t, 0, 0)
        row.update({f"oof_{k}": v for k, v in oof_m.items()
                    if k not in ("total_cost", "cost_per_customer")})

        # validation — descriptive only, NOT used for selection
        val_m = eval_block(y_val_v, val_prob, t, 0, 0)
        row.update({f"val_{k}": v for k, v in val_m.items()
                    if k not in ("total_cost", "cost_per_customer")})

        for scen, costs in SCENARIOS.items():
            oc = eval_block(y_train_v, oof_prob, t,
                            costs["fn_cost"], costs["fp_cost"])
            vc = eval_block(y_val_v, val_prob, t,
                            costs["fn_cost"], costs["fp_cost"])
            row[f"oof_cost_{scen}"] = oc["total_cost"]
            row[f"oof_cost_per_cust_{scen}"] = oc["cost_per_customer"]
            row[f"val_cost_{scen}"] = vc["total_cost"]
            row[f"val_cost_per_cust_{scen}"] = vc["cost_per_customer"]

        rows.append(row)
    cmp_df = pd.DataFrame(rows)
    sel = cmp_df[cmp_df["threshold"] == SELECTED_THRESHOLD].iloc[0]
    manual = (sel["oof_FN"] * SCENARIOS["conservative"]["fn_cost"]
              + sel["oof_FP"] * SCENARIOS["conservative"]["fp_cost"])
    assert manual == sel["oof_cost_conservative"]
    print(f"Manual cost check @t={SELECTED_THRESHOLD}: "
          f"{sel['oof_FN']}*10000 + {sel['oof_FP']}*2000 = {manual}")
    decision = {
        "stage": "13.2 — Final model and operating threshold freeze",
        "model": {
            "algorithm": "XGBoost",
            "artifact": "models/xgboost_utilization_only.joblib",
            "hyperparameters": {
                k: clf_params[k] for k in [
                    "objective", "n_estimators", "learning_rate",
                    "max_depth", "min_child_weight", "subsample",
                    "colsample_bytree", "gamma", "reg_alpha",
                    "reg_lambda", "random_state", "n_jobs",
                ]
            },
        },
        "preprocessing": {
            "factory": "build_preprocessor",
            "model_type": "tree",
            "feature_set": "utilization",
            "transformed_features": 38,
            "steps": ["cleaning", "utilization_engineering",
                      "encoding_scaling"],
        },
        "calibration": "none — raw uncalibrated probabilities "
                       "(calibration study found raw already "
                       "well-calibrated, ECE=0.012)",
        "operating_threshold": SELECTED_THRESHOLD,
        "classification_rule": "predicted_default = "
                               "probability >= threshold",
        "selection_data": {
            "source": "results/repeated_oof_predictions.csv",
            "rows": "repeat_seed == 'avg', model == 'XGBoost'",
            "n_observations": 21000,
            "labels": "y_train",
            "validation_used_for_selection": False,
        },
        "threshold_candidates_evaluated": CANDIDATE_THRESHOLDS,
        "cost_scenarios_hypothetical_INR": SCENARIOS,
        "rationale": (
            "0.18 is the OOF cost-minimising threshold under the "
            "conservative scenario (FN=10,000 / FP=2,000) and sits "
            "between the balanced (0.10) and default (0.50) "
            "operating points. It roughly doubles recall vs 0.50 "
            "(0.71 vs 0.37 on OOF) while keeping precision "
            "moderate, and is far less degenerate than the "
            "high-risk thresholds (0.05-0.10) which flag >90% of "
            "customers. Chosen as the defensible middle ground "
            "absent real bank loss parameters."
        ),
        "caveats": [
            "All cost figures are hypothetical illustrations, "
            "not bank loss estimates.",
            "Validation metrics are descriptive only and were "
            "not used for threshold selection.",
            "Test set was never accessed.",
        ],
    }
    (RESULTS_DIR := PROJECT_ROOT / "results")
    with open(RESULTS_DIR / "final_model_decision.json", "w") as f:
        json.dump(decision, f, indent=2)
    L = []
    L.append("=" * 78)
    L.append("STAGE 13.2 — FINAL MODEL AND OPERATING THRESHOLD FREEZE")
    L.append("=" * 78)
    L.append("")
    L.append("FINAL MODEL")
    L.append(f"  XGBoost | utilization-only | 38 transformed features")
    L.append(f"  artifact: models/xgboost_utilization_only.joblib")
    L.append(f"  n_estimators={clf_params['n_estimators']} "
             f"lr={clf_params['learning_rate']} "
             f"max_depth={clf_params['max_depth']} "
             f"subsample={clf_params['subsample']} "
             f"colsample_bytree={clf_params['colsample_bytree']} "
             f"gamma={clf_params['gamma']} "
             f"reg_alpha={clf_params['reg_alpha']} "
             f"reg_lambda={clf_params['reg_lambda']}")
    L.append("  probabilities: RAW (uncalibrated)")
    L.append("")
    L.append("THRESHOLD-INDEPENDENT METRICS")
    L.append(f"  OOF (21,000 train): ROC-AUC={oof_roc:.4f} "
             f"PR-AUC={oof_pr:.4f}")
    L.append(f"  Validation(4,500): ROC-AUC={val_roc:.4f} "
             f"PR-AUC={val_pr:.4f}  (descriptive only)")
    L.append("")
    L.append("=" * 78)
    L.append("THRESHOLD COMPARISON — OOF (selection) / VAL (descriptive)")
    L.append("=" * 78)
    L.append("")
    hdr = (f"{'t':>5s} | {'OOF TN/FP/FN/TP':>22s} | {'OOF acc/P/R/F1':>26s}"
           f" | {'OOF cost C/B/H (INR)':>30s}")
    L.append(hdr)
    L.append("-" * len(hdr))
    for _, r in cmp_df.iterrows():
        L.append(
            f"{r['threshold']:5.2f} | "
            f"{int(r['oof_TN']):>5d}/{int(r['oof_FP']):>5d}/"
            f"{int(r['oof_FN']):>5d}/{int(r['oof_TP']):>5d} | "
            f"{r['oof_accuracy']:.3f}/{r['oof_precision']:.3f}/"
            f"{r['oof_recall']:.3f}/{r['oof_f1']:.3f} | "
            f"{r['oof_cost_conservative']:>10,.0f} "
            f"{r['oof_cost_balanced']:>10,.0f} "
            f"{r['oof_cost_high_risk']:>10,.0f}"
        )
    L.append("")
    L.append("Validation behaviour at same thresholds (NOT used "
             "for selection):")
    L.append(f"{'t':>5s} | {'VAL acc/P/R/F1':>26s} | "
             f"{'VAL cost C/B/H (INR)':>30s}")
    L.append("-" * 70)
    for _, r in cmp_df.iterrows():
        L.append(
            f"{r['threshold']:5.2f} | "
            f"{r['val_accuracy']:.3f}/{r['val_precision']:.3f}/"
            f"{r['val_recall']:.3f}/{r['val_f1']:.3f} | "
            f"{r['val_cost_conservative']:>10,.0f} "
            f"{r['val_cost_balanced']:>10,.0f} "
            f"{r['val_cost_high_risk']:>10,.0f}"
        )
    L.append("")
    L.append("=" * 78)
    L.append("DECISION")
    L.append("=" * 78)
    L.append("")
    L.append(f"SELECTED OPERATING THRESHOLD: {SELECTED_THRESHOLD}")
    L.append("Classification rule: predicted_default = "
             "probability >= threshold")
    L.append("")
    L.append("Rationale:")
    L.append("  - 0.18 is the OOF cost-minimising threshold under "
             "the conservative scenario (FN=10k/FP=2k) identified "
             "in Stage 12.1, and was confirmed as a robust interior "
             "point in Stage 12.1.1's fine-grid analysis.")
    L.append("  - It improves OOF recall from ~0.37 (t=0.5) to "
             "~0.71 while keeping the model from degenerating into "
             "flagging nearly everyone (unlike t<=0.10).")
    L.append("  - It is the middle ground across the three "
             "hypothetical cost regimes; absent real loss-given-"
             "default parameters, a moderate threshold is the "
             "defensible default.")
    L.append("")
    L.append("Trade-offs:")
    L.append(f"  - OOF @0.18: acc={sel['oof_accuracy']:.3f} "
             f"P={sel['oof_precision']:.3f} R={sel['oof_recall']:.3f} "
             f"F1={sel['oof_f1']:.3f}")
    L.append(f"  - OOF costs @0.18 (hypothetical INR): "
             f"conservative={sel['oof_cost_conservative']:,.0f}, "
             f"balanced={sel['oof_cost_balanced']:,.0f}, "
             f"high_risk={sel['oof_cost_high_risk']:,.0f}")
    L.append("  - Validation shows the same qualitative behaviour "
             "(descriptive only).")
    L.append("")
    L.append("IMPORTANT: all cost figures are HYPOTHETICAL "
             "illustrations. A production threshold requires real "
             "bank loss parameters (LGD, exposure, cost of "
             "intervention).")
    L.append("")
    L.append("Freeze record written to results/final_model_decision.json")
    L.append("Test set was NEVER accessed.")
    report_text = "\n".join(L)
    (PROJECT_ROOT / "results"
     / "final_model_decision_report.txt").write_text(
        report_text, encoding="utf-8"
    )
    print(report_text)
    print("\nSaved:")
    print(" - results/final_model_decision.json")
    print(" - results/final_model_decision_report.txt")


if __name__ == "__main__":
    main()
