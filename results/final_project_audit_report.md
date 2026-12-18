# Final Project Audit Report

**Project:** Credit Card Default Prediction
**Date:** 2026-12-18
**Scope:** Full repository audit + verification of final results. Documentation/quality task only — no modelling changes were made.

---

## 1. Repository structure

```
credit_default_prediction/
├── app/main.py                  (empty stub)
├── config.py                    (empty stub)
├── conftest.py                  (pytest sys.path helper)
├── requirements.txt             (unpinned dependencies)
├── .gitignore                   (EMPTY — 0 bytes)
├── README.md                    (was empty; now written)
├── data/raw/                    (UCI .xls dataset — DO NOT redistribute)
├── experiments/
│   ├── 01–06_*.py               (all empty stubs)
│   └── 07–09_*.py               (feature-engineering experiments)
├── models/                      (21 .joblib artifacts)
├── reports/                     (2 EDA PNGs)
├── results/                     (all experiment outputs)
├── src/
│   ├── data/                    (EDA/inspection scripts)
│   ├── evaluation/              (calibration, OOF, SHAP, cost, final eval)
│   ├── explainability/          (empty stub: shap_analysis.py)
│   ├── models/                  (per-algorithm train/tune/analyze)
│   └── preprocessing/           (split, preprocess factory, FE)
└── tests/                       (54 tests, all passing)
```

Module responsibilities are clear: `src/preprocessing` (data prep), `src/models/<algo>/` (train/tune/analyze per algorithm), `src/evaluation/` (calibration, OOF, cost, final), `experiments/` (controlled feature-set comparisons), `tests/` (pytest).

---

## 2. Findings

### Critical

*None.* No secrets, no credentials, no evidence of test-set leakage in the modelling pipeline, and the frozen model/threshold were not modified by the final evaluation.

### Important

1. **`.gitignore` is empty (0 bytes).** The workspace is not currently a git repository, but on first push everything — including `data/raw/*.xls` (UCI dataset, redistribution-restricted), `models/*.joblib` (21 binary artifacts), `results/` outputs, `.venv/`, `__pycache__/` — would be committable. A proper `.gitignore` is required **before** creating the GitHub repo.

2. **All experiment/evaluation scripts execute at import.** Every script under `src/` and `experiments/` runs its full pipeline at module top level — none use `if __name__ == "__main__":` guards. Consequence: `import src.models.xgboost.tune_xgboost` would trigger a multi-hour grid search. Scripts work correctly via `python -m src...` (the documented pattern) and nothing in `tests/` imports them, so this is a hygiene/reuse hazard, not an active bug.

3. **`requirements.txt` is unpinned.** All dependencies are bare names (`xgboost`, `lightgbm==` absent, etc.). Reproducing exact results requires the versions present in `.venv` (e.g. lightgbm 4.7.0, catboost 1.2.10, shap 0.54.1) which are not recorded. Recommend `pip freeze` or minimum-version pins.

4. **Empty stub files with misleading names.** `experiments/01_eda.py` through `06_explainability.py`, plus `config.py`, `app/main.py`, `src/evaluation/calibration.py`, `src/evaluation/metrics.py`, `src/explainability/shap_analysis.py`, `src/models/train.py`, `src/models/predict.py` are all 0-byte placeholders. They suggest functionality that does not exist (e.g. `src/evaluation/calibration.py` vs the real `probability_calibration.py`).

### Minor

5. **Metric/confusion-matrix helpers duplicated** across ~10 evaluation scripts rather than shared (the empty `src/evaluation/metrics.py` was presumably intended for this).
6. **Two output directories** (`reports/` for 2 EDA PNGs vs `results/` for everything else) — inconsistent convention.
7. **`xlrd` deprecation warning** on every dataset load (Pandas4Warning) — cosmetic; `engine="calamine"` would silence it.
8. **README.md was empty** — now written (this task).

### Passed

- **No hardcoded absolute paths.** All scripts resolve paths via `Path(__file__).resolve().parents[2]` + `PROJECT_ROOT`. Verified by grep — zero `D:\`/`C:\Users` literals in source.
- **Leakage safeguards verified.** `split_data()` is a single stratified 70/15/15 split (random_state=42). `build_preprocessor()` returns fresh pipelines fitted only on the data passed to `fit()` — in CV each fold refits preprocessing on its train portion only; calibrators fit on OOF predictions + y_train only; threshold selection used OOF only; the test set was loaded exactly once in `final_test_evaluation.py` for reporting.
- **Frozen decision integrity.** `final_test_evaluation.py` audits the artifact against `final_model_decision.json` before predicting (passed); no refit anywhere in that script.
- **Saved-model self-containment.** All `.joblib` pipelines embed their own fitted preprocessing — verified loadable and predictive without the factory.
- **Tests:** 54/54 pass (`pytest tests/`), covering preprocessing factory independence, feature counts (29/34/38/43), engineered features, cleaning rules — all on synthetic data (no full-dataset load at collection).
- **No duplicated/ineffective grid parameters remain** in the corrected tuning scripts (LightGBM `subsample_freq=1`, CatBoost `bagging_temperature`/`min_data_in_leaf` removed).
- **Consistent execution pattern:** `python -m src.<module>` from repo root with `.venv` Python.

---

## 3. Final results verification

Cross-checked `results/final_test_evaluation.json`, `final_model_decision.json`, and `final_validation_vs_test_comparison.csv` against the freeze record. **All numbers match — no discrepancies found.**

| Item | Verified value |
|---|---|
| Algorithm | XGBoost, `xgboost_utilization_only.joblib` |
| Features | utilization-only, 38 transformed |
| Hyperparameters | n=300, lr=0.03, depth=4, subsample=0.8, colsample_bytree=0.8, gamma=0.5, reg_alpha=1, reg_lambda=10 |
| Probabilities | raw, uncalibrated |
| Threshold | 0.18, rule `p >= 0.18` |
| Test n / prevalence | 4,500 / 22.13% |
| Confusion (TN/FP/FN/TP) | 2484 / 1020 / 298 / 698 |
| Accuracy / P / R / F1 | 0.7071 / 0.4063 / 0.7008 / 0.5144 |
| Specificity / FPR / FNR | 0.7089 / 0.2911 / 0.2992 |
| ROC-AUC / PR-AUC | 0.7850 / 0.5661 (average_precision) |
| Brier / LogLoss / ECE | 0.1340 / 0.4263 / 0.0108 (10 uniform-width bins) |
| Costs (hypothetical) | ₹50.2L / ₹80.0L / ₹139.6L (C/B/H) |

Baseline context (test): all-default ₹70.08L, all-non-default ₹99.6L/₹199.2L/₹398.4L per scenario.

---

## 4. Reproducibility assessment

- **Environment:** Windows + `.venv`; `python -m` module execution. Works today; fragile tomorrow due to unpinned `requirements.txt`.
- **Reproducing training/tuning:** possible but expensive (grid searches = hundreds of fits); scripts must be run individually — there is no orchestration/`Makefile`/pipeline runner and no documented execution order beyond file naming.
- **Reproducing final evaluation:** `python -m src.evaluation.final_test_evaluation` — cheap, deterministic, requires only the saved artifact + dataset.
- **Tests:** `python -m pytest tests/` — fast, hermetic.

---

## 5. Recommended cleanup (requires owner approval — NOT applied)

1. Populate `.gitignore` (`data/`, `models/`, `results/` or selected subsets, `.venv/`, `__pycache__/`, `.pytest_cache/`) **before** `git init`/push.
2. Pin `requirements.txt` (`pip freeze` or `>=` minimums).
3. Add `if __name__ == "__main__":` guards to experiment scripts (or accept script-only usage and document it).
4. Delete or fill the 8 empty stub files — or leave as-is if they mark planned work.
5. Consolidate duplicated metric helpers into `src/evaluation/metrics.py`.
6. Merge `reports/` outputs into `results/` or document the split.
