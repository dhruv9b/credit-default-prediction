"""
Stage 12.1 — Financial cost-based threshold analysis.

Model: XGBoost utilization-only (xgboost_utilization_only.joblib,
38 transformed features, raw uncalibrated probabilities).

Methodology:
  - Threshold SELECTION on averaged OOF predictions over the
    21,000 training observations (repeat_seed == "avg").
  - Threshold EVALUATION on the 4,500-observation validation
    split using the saved fitted artifact's predict_proba.
  - Test set is never loaded or accessed.

Cost scenarios are HYPOTHETICAL illustrations (INR), not bank
loss estimates:
  conservative : FN=10,000  FP=2,000
  balanced     : FN=20,000  FP=2,000
  high_risk    : FN=40,000  FP=2,000

Outputs (new files only):
  results/financial_cost_thresholds_oof.csv
  results/financial_cost_thresholds_validation.csv
  results/financial_cost_scenario_summary.csv
  results/financial_cost_baselines.csv
  results/financial_cost_analysis_report.txt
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


def main():
    THRESHOLDS = np.round(np.arange(0.05, 0.951, 0.01), 2)
    SCENARIOS = {
        "conservative": {"fn_cost": 10000, "fp_cost": 2000},
        "balanced":     {"fn_cost": 20000, "fp_cost": 2000},
        "high_risk":    {"fn_cost": 40000, "fp_cost": 2000},
    }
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
    assert len(val_prob) == len(y_val)
    print("Data verified: OOF=21000, val=4500, probs valid")
    def evaluate_at_threshold(y, prob, threshold,
                              fn_cost, fp_cost):
        pred = (prob >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(
            y, pred, labels=[0, 1]
        ).ravel()

        total_cost = fn * fn_cost + fp * fp_cost
        n = len(y)

        return {
            "TN": int(tn), "FP": int(fp),
            "FN": int(fn), "TP": int(tp),
            "accuracy": accuracy_score(y, pred),
            "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred, zero_division=0),
            "f1": f1_score(y, pred, zero_division=0),
            "total_cost": float(total_cost),
            "cost_per_customer": total_cost / n,
        }
    def sweep(y, prob, fn_cost, fp_cost):
        rows = []
        for t in THRESHOLDS:
            m = evaluate_at_threshold(y, prob, t, fn_cost, fp_cost)
            rows.append({"threshold": t, **m})
        return pd.DataFrame(rows)
    def baseline_eval(y, policy, fn_cost, fp_cost):
        """policy: 't0.5' | 'all_nondefault' | 'all_default'"""
        if policy == "t0.5":
            prob = val_prob if len(y) == len(val_prob) else oof_prob
            pred = (prob >= 0.5).astype(int)
        elif policy == "all_nondefault":
            pred = np.zeros(len(y), dtype=int)
        else:
            pred = np.ones(len(y), dtype=int)

        tn, fp, fn, tp = confusion_matrix(
            y, pred, labels=[0, 1]
        ).ravel()
        total_cost = fn * fn_cost + fp * fp_cost

        return {
            "policy": policy,
            "TN": int(tn), "FP": int(fp),
            "FN": int(fn), "TP": int(tp),
            "accuracy": accuracy_score(y, pred),
            "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred, zero_division=0),
            "f1": f1_score(y, pred, zero_division=0),
            "total_cost": float(total_cost),
            "cost_per_customer": total_cost / len(y),
        }
    baseline_rows = []
    for scenario in SCENARIOS:
        for policy in ["t0.5", "all_nondefault", "all_default"]:
            for split_name, y, prob in [
                ("oof", y_train.values, oof_prob),
                ("validation", y_val.values, val_prob),
            ]:
                row = baseline_eval(
                    y, policy,
                    SCENARIOS[scenario]["fn_cost"],
                    SCENARIOS[scenario]["fp_cost"],
                )
                baseline_rows.append({
                    "scenario": scenario,
                    "dataset": split_name,
                    **row,
                })
    baselines_df = pd.DataFrame(baseline_rows)
    oof_all = []
    val_all = []
    for scenario, costs in SCENARIOS.items():
        df_oof = sweep(y_train.values, oof_prob,
                       costs["fn_cost"], costs["fp_cost"])
        df_oof.insert(0, "scenario", scenario)
        df_oof.insert(1, "dataset", "oof")
        oof_all.append(df_oof)

        df_val = sweep(y_val.values, val_prob,
                       costs["fn_cost"], costs["fp_cost"])
        df_val.insert(0, "scenario", scenario)
        df_val.insert(1, "dataset", "validation")
        val_all.append(df_val)
    oof_sweep_df = pd.concat(oof_all, ignore_index=True)
    val_sweep_df = pd.concat(val_all, ignore_index=True)
    summary_rows = []
    manual_check_printed = False
    for scenario, costs in SCENARIOS.items():

        oof_sc = oof_sweep_df[oof_sweep_df["scenario"] == scenario]
        min_cost = oof_sc["total_cost"].min()
        tied = oof_sc[oof_sc["total_cost"] == min_cost]

        # documented tie-break: highest OOF F1, then lowest threshold
        best_f1 = tied["f1"].max()
        tied2 = tied[tied["f1"] == best_f1]
        chosen_t = float(tied2["threshold"].min())

        chosen_oof = evaluate_at_threshold(
            y_train.values, oof_prob, chosen_t,
            costs["fn_cost"], costs["fp_cost"]
        )
        chosen_val = evaluate_at_threshold(
            y_val.values, val_prob, chosen_t,
            costs["fn_cost"], costs["fp_cost"]
        )

        # 0.50 baseline on validation for comparison
        base_val = evaluate_at_threshold(
            y_val.values, val_prob, 0.5,
            costs["fn_cost"], costs["fp_cost"]
        )

        summary_rows.append({
            "scenario": scenario,
            "fn_cost": costs["fn_cost"],
            "fp_cost": costs["fp_cost"],
            "optimal_threshold": chosen_t,
            "n_tied_thresholds": len(tied),
            "tied_thresholds": ",".join(
                f"{t:.2f}" for t in sorted(tied["threshold"])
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
            "val_cost_at_0.5": base_val["total_cost"],
            "val_cost_per_customer_0.5":
                base_val["cost_per_customer"],
            "val_f1_at_0.5": base_val["f1"],
            "cost_saving_vs_0.5":
                base_val["total_cost"] - chosen_val["total_cost"],
        })

        # manual cost verification for one example
        if not manual_check_printed:
            example = chosen_val
            manual = (example["FN"] * costs["fn_cost"]
                      + example["FP"] * costs["fp_cost"])
            assert manual == example["total_cost"]
            print(
                f"\nManual cost check ({scenario}): "
                f"FN={example['FN']}*{costs['fn_cost']} + "
                f"FP={example['FP']}*{costs['fp_cost']} = {manual}"
            )
            manual_check_printed = True
    summary_df = pd.DataFrame(summary_rows)
    results_dir = PROJECT_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    oof_sweep_df.round(6).to_csv(
        results_dir / "financial_cost_thresholds_oof.csv", index=False
    )
    val_sweep_df.round(6).to_csv(
        results_dir / "financial_cost_thresholds_validation.csv",
        index=False
    )
    summary_df.round(6).to_csv(
        results_dir / "financial_cost_scenario_summary.csv",
        index=False
    )
    baselines_df.round(6).to_csv(
        results_dir / "financial_cost_baselines.csv", index=False
    )
    report_lines = []
    report_lines.append("=" * 78)
    report_lines.append("STAGE 12.1 — FINANCIAL COST-BASED THRESHOLD ANALYSIS")
    report_lines.append("=" * 78)
    report_lines.append("")
    report_lines.append("Model: XGBoost utilization-only")
    report_lines.append("  artifact: models/xgboost_utilization_only.joblib")
    report_lines.append("  feature_set: utilization (38 transformed features)")
    report_lines.append("  probabilities: RAW (uncalibrated)")
    report_lines.append("")
    report_lines.append("Data:")
    report_lines.append("  threshold selection: averaged OOF probs, "
                        "21,000 training obs (repeat_seed=='avg')")
    report_lines.append("  evaluation: validation split, 4,500 obs")
    report_lines.append("  test set: NEVER ACCESSED")
    report_lines.append("")
    report_lines.append("Threshold grid: 0.05 .. 0.95 step 0.01 "
                        "(91 thresholds)")
    report_lines.append("Rule: predict default when p >= threshold")
    report_lines.append("")
    report_lines.append("COST ASSUMPTIONS ARE HYPOTHETICAL (INR):")
    report_lines.append("  conservative : FN=10,000  FP=2,000")
    report_lines.append("  balanced     : FN=20,000  FP=2,000")
    report_lines.append("  high_risk    : FN=40,000  FP=2,000")
    report_lines.append("  (illustrative only — NOT bank loss estimates)")
    report_lines.append("")
    report_lines.append("-" * 78)
    report_lines.append("OPTIMAL THRESHOLDS (selected on OOF cost only)")
    report_lines.append("-" * 78)
    for _, r in summary_df.iterrows():
        report_lines.append("")
        report_lines.append(
            f"Scenario: {r['scenario']} "
            f"(FN={int(r['fn_cost'])}, FP={int(r['fp_cost'])})"
        )
        report_lines.append(
            f"  optimal threshold : {r['optimal_threshold']:.2f}"
        )
        if r["n_tied_thresholds"] > 1:
            report_lines.append(
                f"  tied thresholds  : {r['tied_thresholds']} "
                f"({int(r['n_tied_thresholds'])} ties; "
                "tie-break: max OOF F1, then lowest threshold)"
            )
        report_lines.append(
            f"  OOF   : cost={r['oof_total_cost']:.0f} "
            f"({r['oof_cost_per_customer']:.2f}/cust) "
            f"TN={int(r['oof_TN'])} FP={int(r['oof_FP'])} "
            f"FN={int(r['oof_FN'])} TP={int(r['oof_TP'])} "
            f"F1={r['oof_f1']:.4f}"
        )
        report_lines.append(
            f"  VAL   : cost={r['val_total_cost']:.0f} "
            f"({r['val_cost_per_customer']:.2f}/cust) "
            f"TN={int(r['val_TN'])} FP={int(r['val_FP'])} "
            f"FN={int(r['val_FN'])} TP={int(r['val_TP'])} "
            f"acc={r['val_accuracy']:.4f} P={r['val_precision']:.4f} "
            f"R={r['val_recall']:.4f} F1={r['val_f1']:.4f}"
        )
        report_lines.append(
            f"  VAL @0.50 baseline: cost={r['val_cost_at_0.5']:.0f} "
            f"({r['val_cost_per_customer_0.5']:.2f}/cust) "
            f"F1={r['val_f1_at_0.5']:.4f}"
        )
        report_lines.append(
            f"  saving vs 0.50    : "
            f"{r['cost_saving_vs_0.5']:.0f} INR"
        )
    report_lines.append("")
    report_lines.append("-" * 78)
    report_lines.append("BASELINES (validation, per scenario)")
    report_lines.append("-" * 78)
    for _, r in baselines_df[
        baselines_df["dataset"] == "validation"
    ].iterrows():
        report_lines.append(
            f"  {r['scenario']:13s} {r['policy']:16s} "
            f"cost={r['total_cost']:.0f} "
            f"({r['cost_per_customer']:.2f}/cust) "
            f"acc={r['accuracy']:.4f} F1={r['f1']:.4f}"
        )
    report_lines.append("")
    report_lines.append("-" * 78)
    report_lines.append("LIMITATIONS")
    report_lines.append("-" * 78)
    report_lines.append("  - Costs are hypothetical flat amounts per error;")
    report_lines.append("    real losses vary by exposure, recovery rate,")
    report_lines.append("    and time-to-default.")
    report_lines.append("  - Thresholds were selected on OOF (train) and")
    report_lines.append("    evaluated once on validation — results may")
    report_lines.append("    not generalise to the untouched test set.")
    report_lines.append("  - No calibration was applied; probabilities are")
    report_lines.append("    raw XGBoost outputs.")
    report_lines.append("  - Cost-optimal thresholds optimise expected")
    report_lines.append("    cost, NOT accuracy or F1.")
    report_lines.append("")
    report_text = "\n".join(report_lines)
    (results_dir / "financial_cost_analysis_report.txt").write_text(
        report_text, encoding="utf-8"
    )
    print(report_text)
    print("\nSaved:")
    for f in [
        "financial_cost_thresholds_oof.csv",
        "financial_cost_thresholds_validation.csv",
        "financial_cost_scenario_summary.csv",
        "financial_cost_baselines.csv",
        "financial_cost_analysis_report.txt",
    ]:
        print(" -", "results/" + f)


if __name__ == "__main__":
    main()
