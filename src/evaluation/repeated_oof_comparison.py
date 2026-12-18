"""
Repeated stratified CV with out-of-fold (OOF) predictions.

Compares XGBoost, LightGBM and CatBoost under identical folds:
  - 5-fold StratifiedKFold x 3 repeats (seeds 42, 43, 44)
  - Training data only (21,000 observations)
  - 15 fits per model, 45 total

Each fold gets a FRESH preprocessing pipeline (fitted only on that
fold's training portion) and a FRESH unfitted classifier carrying
the exact hyperparameters of the reference artifacts:

  XGBoost : models/xgboost_utilization_only.joblib          (38 feats)
  LightGBM: models/best_lightgbm_regularized.joblib          (29 feats)
  CatBoost: models/best_catboost_regularized_corrected.joblib(29 feats)

Outputs (new files, nothing overwritten):
  results/repeated_oof_predictions.csv
  results/repeated_oof_fold_metrics.csv
  results/repeated_oof_summary.csv
  results/repeated_oof_paired_comparison.csv
"""

import sys

import numpy as np
import pandas as pd
import joblib

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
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

REPEATS = [42, 43, 44]
N_SPLITS = 5
THRESHOLDS = [0.5, 0.30, 0.25, 0.20]


def main():
    MODELS = {
        "XGBoost": {
            "classifier": XGBClassifier,
            "params": dict(
                objective="binary:logistic",
                eval_metric="logloss",
                n_estimators=300,
                learning_rate=0.03,
                max_depth=4,
                min_child_weight=1,
                subsample=0.8,
                colsample_bytree=0.8,
                gamma=0.5,
                reg_alpha=1,
                reg_lambda=10,
                random_state=42,
                n_jobs=1
            ),
            "feature_set": "utilization",
            "reference": "models/xgboost_utilization_only.joblib",
        },
        "LightGBM": {
            "classifier": LGBMClassifier,
            "params": dict(
                objective="binary",
                metric="binary_logloss",
                n_estimators=200,
                learning_rate=0.03,
                num_leaves=15,
                min_child_samples=30,
                min_split_gain=0.1,
                reg_alpha=1,
                reg_lambda=10,
                subsample=1.0,
                subsample_freq=1,
                colsample_bytree=0.8,
                random_state=42,
                n_jobs=1,
                verbose=-1
            ),
            "feature_set": "original",
            "reference": "models/best_lightgbm_regularized.joblib",
        },
        "CatBoost": {
            "classifier": CatBoostClassifier,
            "params": dict(
                iterations=300,
                learning_rate=0.03,
                depth=6,
                l2_leaf_reg=5,
                leaf_estimation_iterations=10,
                random_strength=0,
                grow_policy="SymmetricTree",
                loss_function="Logloss",
                eval_metric="AUC",
                random_seed=42,
                thread_count=1,
                verbose=False,
                allow_writing_files=False
            ),
            "feature_set": "original",
            "reference": "models/best_catboost_regularized_corrected.joblib",
        },
    }
    df = pd.read_excel(DATA_PATH, header=1)
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)
    assert len(X_train) == 21000
    assert X_train.index.isin(df.index).all()
    model_names = list(MODELS)
    n_models = len(model_names)
    n_obs = len(X_train)
    oof_probs = np.full((len(REPEATS), n_obs, n_models), np.nan)
    fold_records = []
    for rep_i, seed in enumerate(REPEATS):

        cv = StratifiedKFold(
            n_splits=N_SPLITS, shuffle=True, random_state=seed
        )
        splits = list(cv.split(X_train, y_train))

        # identical fold indices for every model in this repeat
        fold_index_sets = [
            (tr.tolist(), va.tolist()) for tr, va in splits
        ]

        for model_i, (name, cfg) in enumerate(MODELS.items()):

            for fold_i, (tr_idx, va_idx) in enumerate(fold_index_sets):

                # fresh preprocessor + fresh classifier per fold
                pipeline = Pipeline([
                    (
                        "preprocessing",
                        build_preprocessor("tree", cfg["feature_set"])
                    ),
                    ("classifier", cfg["classifier"](**cfg["params"]))
                ])

                X_tr = X_train.iloc[tr_idx]
                X_va = X_train.iloc[va_idx]
                y_tr = y_train.iloc[tr_idx]
                y_va = y_train.iloc[va_idx]

                pipeline.fit(X_tr, y_tr)

                proba = pipeline.predict_proba(X_va)[:, 1]

                # store at the observation positions of X_train
                oof_probs[rep_i, va_idx, model_i] = proba

                fold_records.append({
                    "repeat_seed": seed,
                    "repeat": rep_i,
                    "fold": fold_i,
                    "model": name,
                    "n_train": len(tr_idx),
                    "n_test": len(va_idx),
                    "roc_auc": roc_auc_score(y_va, proba),
                    "pr_auc": average_precision_score(y_va, proba),
                })

            print(f"seed={seed} {name} done")
    assert not np.isnan(oof_probs).any(), "missing OOF predictions"
    assert ((oof_probs >= 0) & (oof_probs <= 1)).all(), "proba out of [0,1]"
    assert np.isfinite(oof_probs).all(), "non-finite probabilities"
    avg_oof = oof_probs.mean(axis=0)  # (n_obs, n_models)
    fold_df = pd.DataFrame(fold_records)
    fold_summary = (
        fold_df
        .groupby("model")
        .agg(
            n_folds=("roc_auc", "size"),
            roc_auc_mean=("roc_auc", "mean"),
            roc_auc_std=("roc_auc", "std"),
            pr_auc_mean=("pr_auc", "mean"),
            pr_auc_std=("pr_auc", "std"),
        )
        .round(6)
    )
    repeat_rows = []
    for rep_i, seed in enumerate(REPEATS):
        for model_i, name in enumerate(model_names):
            proba = oof_probs[rep_i, :, model_i]
            repeat_rows.append({
                "repeat_seed": seed,
                "model": name,
                "roc_auc": roc_auc_score(y_train, proba),
                "pr_auc": average_precision_score(y_train, proba),
            })
    repeat_df = pd.DataFrame(repeat_rows)
    def threshold_row(y, proba, threshold):
        pred = (proba >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(
            y, pred, labels=[0, 1]
        ).ravel()
        return {
            "threshold": threshold,
            "accuracy": accuracy_score(y, pred),
            "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred, zero_division=0),
            "f1": f1_score(y, pred, zero_division=0),
            "TN": tn, "FP": fp, "FN": fn, "TP": tp,
        }
    summary_rows = []
    for model_i, name in enumerate(model_names):
        proba = avg_oof[:, model_i]

        base = {
            "model": name,
            "feature_set": MODELS[name]["feature_set"],
            "roc_auc": roc_auc_score(y_train, proba),
            "pr_auc": average_precision_score(y_train, proba),
        }
        summary_rows.append({**base, **threshold_row(y_train, proba, 0.5)})

        for t in (0.30, 0.25, 0.20):
            m = threshold_row(y_train, proba, t)
            summary_rows.append({
                "model": name,
                "feature_set": MODELS[name]["feature_set"],
                "roc_auc": base["roc_auc"],
                "pr_auc": base["pr_auc"],
                **{k: v for k, v in m.items() if k != "threshold"},
                "threshold": t,
            })
    summary_df = pd.DataFrame(summary_rows)
    paired_rows = []
    for a, b in [("XGBoost", "LightGBM"),
                 ("XGBoost", "CatBoost"),
                 ("LightGBM", "CatBoost")]:
        ia, ib = model_names.index(a), model_names.index(b)
        fa = fold_df[fold_df["model"] == a].sort_values(
            ["repeat", "fold"]
        )
        fb = fold_df[fold_df["model"] == b].sort_values(
            ["repeat", "fold"]
        )
        assert (fa[["repeat", "fold"]].values
                == fb[["repeat", "fold"]].values).all()

        d_roc = fa["roc_auc"].values - fb["roc_auc"].values
        d_pr = fa["pr_auc"].values - fb["pr_auc"].values

        paired_rows.append({
            "comparison": f"{a} - {b}",
            "mean_diff_roc_auc": d_roc.mean(),
            "std_diff_roc_auc": d_roc.std(),
            "mean_diff_pr_auc": d_pr.mean(),
            "std_diff_pr_auc": d_pr.std(),
            "folds_a_better_roc": int((d_roc > 0).sum()),
            "folds_total": len(d_roc),
        })
    paired_df = pd.DataFrame(paired_rows).round(6)
    results_dir = PROJECT_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    pred_rows = []
    for rep_i, seed in enumerate(REPEATS):
        for model_i, name in enumerate(model_names):
            pred_rows.append(pd.DataFrame({
                "repeat_seed": seed,
                "row_index": X_train.index.values,
                "model": name,
                "oof_prob": oof_probs[rep_i, :, model_i],
                "y": y_train.values,
            }))
    pred_df = pd.concat(pred_rows, ignore_index=True)
    avg_rows = []
    for model_i, name in enumerate(model_names):
        avg_rows.append(pd.DataFrame({
            "repeat_seed": "avg",
            "row_index": X_train.index.values,
            "model": name,
            "oof_prob": avg_oof[:, model_i],
            "y": y_train.values,
        }))
    pred_df = pd.concat([pred_df] + avg_rows, ignore_index=True)
    pred_df.to_csv(results_dir / "repeated_oof_predictions.csv", index=False)
    fold_df.round(6).to_csv(
        results_dir / "repeated_oof_fold_metrics.csv", index=False
    )
    summary_df.round(6).to_csv(
        results_dir / "repeated_oof_summary.csv", index=False
    )
    paired_df.to_csv(
        results_dir / "repeated_oof_paired_comparison.csv", index=False
    )
    print("\n" + "=" * 80)
    print("FOLD-LEVEL SUMMARY (mean +/- std over 15 folds)")
    print("=" * 80)
    print(fold_summary)
    print("\n" + "=" * 80)
    print("PER-REPEAT POOLED OOF")
    print("=" * 80)
    print(repeat_df.round(6).to_string(index=False))
    print("\n" + "=" * 80)
    print("AVERAGED OOF SUMMARY")
    print("=" * 80)
    print(summary_df.round(4).to_string(index=False))
    print("\n" + "=" * 80)
    print("PAIRED COMPARISON")
    print("=" * 80)
    print(paired_df.to_string(index=False))
    print("\nAll outputs saved to results/:")
    for f in [
        "repeated_oof_predictions.csv",
        "repeated_oof_fold_metrics.csv",
        "repeated_oof_summary.csv",
        "repeated_oof_paired_comparison.csv",
    ]:
        print(" -", f)


if __name__ == "__main__":
    main()
