"""
Stage 12.1.1 — High-risk financial threshold refinement.

Extends Stage 12.1: investigates whether the OOF cost-minimizing
threshold for the high-risk scenario (FN=40,000 / FP=2,000 INR,
HYPOTHETICAL) lies below the previous grid minimum of 0.05.

Fine grid: 0.001 .. 0.100 inclusive, step 0.001 (100 thresholds).
Rule: predicted_default = probability >= threshold.

Data:
  - Selection: averaged OOF probs, 21,000 training obs
    (results/repeated_oof_predictions.csv, repeat_seed == "avg")
  - Evaluation: validation split via saved artifact
    models/xgboost_utilization_only.joblib (raw probabilities)
  - Test set is NEVER loaded or accessed.

Outputs (new files only):
  results/financial_cost_high_risk_refinement_oof.csv
  results/financial_cost_high_risk_refinement_validation.csv
  results/financial_cost_high_risk_refinement_summary.csv
"""

import sys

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
    confusion_matrix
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

FN_COST = 40000   # INR, hypothetical
FP_COST = 2000    # INR, hypothetical


def main():
    THRESHOLDS = np.round(np.arange(0.001, 0.1005, 0.001), 3)
    df = pd.read_excel(DATA_PATH, header=1)
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)
    assert len(X_train) == 21000 and len(X_val) == 4500
    oof = pd.read_csv(OOF_PATH, dtype={"repeat_seed": str})
    oof_avg = oof[
        (oof["repeat_seed"] == "avg") & (oof["model"] == "XGBoost")
    ].copy()
    assert len(oof_avg) == 21000
    oof_avg = oof_avg.set_index("row_index").loc[X_train.index]
    assert (oof_avg["y"].values == y_train.values).all()
    oof_prob = oof_avg["oof_prob"].values.astype(float)
    assert np.isfinite(oof_prob).all()
    assert ((oof_prob >= 0) & (oof_prob <= 1)).all()
    model = joblib.load(MODEL_PATH)
    val_prob = model.predict_proba(X_val)[:, 1]
    assert np.isfinite(val_prob).all()
    assert ((val_prob >= 0) & (val_prob <= 1)).all()
    print("Data verified: OOF=21000, val=4500, probs valid")
    def evaluate(y, prob, threshold):
        pred = (prob >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(
            y, pred, labels=[0, 1]
        ).ravel()
        # verify confusion totals
        assert tn + fp + fn + tp == len(y)

        total_cost = fn * FN_COST + fp * FP_COST
        return {
            "threshold": threshold,
            "TN": int(tn), "FP": int(fp),
            "FN": int(fn), "TP": int(tp),
            "accuracy": accuracy_score(y, pred),
            "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred, zero_division=0),
            "f1": f1_score(y, pred, zero_division=0),
            "total_cost": float(total_cost),
            "cost_per_customer": total_cost / len(y),
        }
    def sweep(y, prob):
        return pd.DataFrame(
            [evaluate(y, prob, t) for t in THRESHOLDS]
        )
    oof_df = sweep(y_train.values, oof_prob)
    val_df = sweep(y_val.values, val_prob)
    min_cost = oof_df["total_cost"].min()
    tied = oof_df[oof_df["total_cost"] == min_cost]
    best_f1 = tied["f1"].max()
    tied2 = tied[tied["f1"] == best_f1]
    chosen_t = float(tied2["threshold"].min())
    chosen_oof = oof_df[oof_df["threshold"] == chosen_t].iloc[0]
    chosen_val = evaluate(y_val.values, val_prob, chosen_t)
    ref_005 = evaluate(y_val.values, val_prob, 0.05)
    ref_050 = evaluate(y_val.values, val_prob, 0.50)
    baselines = []
    for name, pred in [
        ("all_nondefault", np.zeros(len(y_val), dtype=int)),
        ("all_default", np.ones(len(y_val), dtype=int)),
    ]:
        tn, fp, fn, tp = confusion_matrix(
            y_val.values, pred, labels=[0, 1]
        ).ravel()
        cost = fn * FN_COST + fp * FP_COST
        baselines.append({
            "policy": name,
            "TN": int(tn), "FP": int(fp),
            "FN": int(fn), "TP": int(tp),
            "accuracy": accuracy_score(y_val.values, pred),
            "precision": precision_score(
                y_val.values, pred, zero_division=0
            ),
            "recall": recall_score(y_val.values, pred, zero_division=0),
            "f1": f1_score(y_val.values, pred, zero_division=0),
            "total_cost": float(cost),
            "cost_per_customer": cost / len(y_val),
        })
    ex = chosen_val
    manual = ex["FN"] * FN_COST + ex["FP"] * FP_COST
    assert manual == ex["total_cost"]
    print(
        f"\nManual cost check: FN={ex['FN']}*{FN_COST} + "
        f"FP={ex['FP']}*{FP_COST} = {manual}"
    )
    summary_rows = [{
        "scenario": "high_risk",
        "fn_cost": FN_COST,
        "fp_cost": FP_COST,
        "grid_min": THRESHOLDS.min(),
        "grid_max": THRESHOLDS.max(),
        "n_thresholds": len(THRESHOLDS),
        "oof_min_cost": min_cost,
        "n_tied_thresholds": len(tied),
        "tied_thresholds": ",".join(
            f"{t:.3f}" for t in sorted(tied["threshold"])
        ),
        "optimal_threshold": chosen_t,
        "optimum_at_grid_boundary": bool(
            chosen_t == THRESHOLDS.min()
            or chosen_t == THRESHOLDS.max()
        ),
        "oof_total_cost": chosen_oof["total_cost"],
        "oof_cost_per_customer": chosen_oof["cost_per_customer"],
        "oof_TN": chosen_oof["TN"], "oof_FP": chosen_oof["FP"],
        "oof_FN": chosen_oof["FN"], "oof_TP": chosen_oof["TP"],
        "oof_f1": chosen_oof["f1"],
        "val_total_cost": chosen_val["total_cost"],
        "val_cost_per_customer": chosen_val["cost_per_customer"],
        "val_TN": chosen_val["TN"], "val_FP": chosen_val["FP"],
        "val_FN": chosen_val["FN"], "val_TP": chosen_val["TP"],
        "val_accuracy": chosen_val["accuracy"],
        "val_precision": chosen_val["precision"],
        "val_recall": chosen_val["recall"],
        "val_f1": chosen_val["f1"],
        "val_cost_at_0.05": ref_005["total_cost"],
        "val_f1_at_0.05": ref_005["f1"],
        "val_cost_at_0.50": ref_050["total_cost"],
        "val_f1_at_0.50": ref_050["f1"],
        "val_cost_all_default": baselines[1]["total_cost"],
        "val_cost_all_nondefault": baselines[0]["total_cost"],
    }]
    summary_df = pd.DataFrame(summary_rows)
    results_dir = PROJECT_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    oof_df.round(6).to_csv(
        results_dir
        / "financial_cost_high_risk_refinement_oof.csv",
        index=False
    )
    val_df.round(6).to_csv(
        results_dir
        / "financial_cost_high_risk_refinement_validation.csv",
        index=False
    )
    summary_df.round(6).to_csv(
        results_dir
        / "financial_cost_high_risk_refinement_summary.csv",
        index=False
    )
    s = summary_rows[0]
    print("\n" + "=" * 74)
    print("STAGE 12.1.1 — HIGH-RISK THRESHOLD REFINEMENT")
    print("=" * 74)
    print("Costs (HYPOTHETICAL, INR): FN=40,000  FP=2,000")
    print(f"Grid: {s['grid_min']} .. {s['grid_max']} step 0.001 "
          f"({s['n_thresholds']} thresholds)")
    print("Selection: OOF cost only | Evaluation: validation")
    print("Test set: NEVER ACCESSED")
    print("-" * 74)
    print(f"OOF minimum cost      : {s['oof_min_cost']:.0f}")
    print(f"Tied thresholds       : {s['tied_thresholds']} "
          f"({s['n_tied_thresholds']} ties)")
    print(f"Chosen threshold      : {s['optimal_threshold']:.3f}")
    print(f"At grid boundary?     : {s['optimum_at_grid_boundary']}")
    print("-" * 74)
    print("VALIDATION at chosen threshold:")
    print(f"  cost={s['val_total_cost']:.0f} "
          f"({s['val_cost_per_customer']:.2f}/cust)")
    print(f"  TN={s['val_TN']} FP={s['val_FP']} "
          f"FN={s['val_FN']} TP={s['val_TP']}")
    print(f"  acc={s['val_accuracy']:.4f} P={s['val_precision']:.4f} "
          f"R={s['val_recall']:.4f} F1={s['val_f1']:.4f}")
    print("-" * 74)
    print("VALIDATION comparisons:")
    print(f"  t=0.001(chosen) : cost={s['val_total_cost']:.0f} "
          f"F1={s['val_f1']:.4f}")
    print(f"  t=0.050        : cost={s['val_cost_at_0.05']:.0f} "
          f"F1={s['val_f1_at_0.05']:.4f}")
    print(f"  t=0.500        : cost={s['val_cost_at_0.50']:.0f} "
          f"F1={s['val_f1_at_0.50']:.4f}")
    print(f"  all_default    : cost={s['val_cost_all_default']:.0f}")
    print(f"  all_nondefault : cost={s['val_cost_all_nondefault']:.0f}")
    print("=" * 74)
    print("\nSaved:")
    print(" - results/financial_cost_high_risk_refinement_oof.csv")
    print(" - results/financial_cost_high_risk_refinement_validation.csv")
    print(" - results/financial_cost_high_risk_refinement_summary.csv")


if __name__ == "__main__":
    main()
