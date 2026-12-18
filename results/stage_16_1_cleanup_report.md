# Stage 16.1 — Repository Safety and Reproducibility Cleanup Report

**Date:** 2026-12-18
**Scope:** `.gitignore`, pinned `requirements.txt`, `__main__` guards. No model logic, preprocessing, evaluation math, artifacts, datasets, or decision records were modified.

---

## 1. Files modified

### `.gitignore` — populated (was 0 bytes)

Ignores: `.venv/`, `__pycache__/`, `*.pyc`, `.pytest_cache/`,
`data/raw/*.xls|*.xlsx|*.csv` (UCI dataset — redistribution-restricted),
`models/*.joblib|*.pkl` (binary artifacts), `results/**/*.png` +
`reports/**/*.png` + stray `*.png` (generated plots), logs, OS/IDE files.

**Deliberately NOT ignored:** all source (`src/`, `experiments/`,
`tests/`), `README.md`, `requirements.txt`, `conftest.py`, and all
`results/*.{csv,json,txt,md}` reports — verified via `git check-ignore`
(after temporary `git init`, since removed; nothing staged or committed):

| Path | Status |
|---|---|
| `.venv/`, `__pycache__/`, `.pytest_cache/` | IGNORED |
| `data/raw/default of credit card clients.xls` | IGNORED |
| `models/best_xgboost.joblib` | IGNORED |
| `results/calibration_curve.png` | IGNORED |
| `results/final_model_decision.json` | TRACKED |
| `results/model_comparison.csv` | TRACKED |
| `README.md`, `requirements.txt`, `src/`, `tests/` | TRACKED |

### `requirements.txt` — pinned (was unpinned)

Exact `==` versions taken from the live `.venv` (`pip list --format=freeze`):

```
numpy==2.5.5          pandas==3.1.2          xlrd==2.0.2
openpyxl==3.1.5       scikit-learn==1.10.0   xgboost==3.4.1
lightgbm==4.7.0       catboost==1.2.10       shap==0.54.1
matplotlib==3.11.2    joblib==1.6.0          pytest==9.2.0
```

**Dropped vs. previous file:** `seaborn` (verified unused — zero imports
in the codebase), `jupyter`/`ipykernel` (VS Code convenience, not needed
to reproduce). No packages upgraded; pins match the working environment.

### `__main__` guards — 54 scripts made import-safe

A one-off AST-based transformer wrapped each script's top-level
executable code into `def main():` + `if __name__ == "__main__": main()`.
Module docstrings, imports, `PROJECT_ROOT`/`sys.path` bootstrap, pure-data
constants, and `matplotlib.use("Agg")` remain at module level; helper
functions moved inside `main()` (nothing imports these scripts, verified).

- **Pass 1:** 41 scripts transformed cleanly.
- **Pass 2 (revised rules):** 13 scripts with interleaved benign setup
  (`MODELS` dicts, `matplotlib.use`) or early execution
  (`analyze_tree_feature_importance.py`, `test_preprocessing.py`)
  transformed after allowing call-free constant assigns and the
  matplotlib backend call as import-safe.
- **Skipped (correctly):** `src/preprocessing/{preprocess,
  feature_engineering,split_data}.py` (pure library / already guarded),
  all `__init__.py`, `tests/`, empty stubs, `conftest.py`, and
  `logistic_regression.py` (already had a guard).

Every transformed file was re-parsed with `ast` and post-verified to
contain no stray top-level execution; `compileall` passes on `src/` +
`experiments/`.

## 2. Verification executed

| Check | Result |
|---|---|
| `python -m compileall -q src experiments` | PASS |
| Import test — 11 representative modules (evaluation, tuning, experiments, preprocessing diagnostics) | PASS — **zero result files written on import** |
| `python -m pytest tests/` | **54 passed** (unchanged) |
| `python -m src.evaluation.final_test_evaluation` | PASS — regenerated identical outputs (test ROC-AUC still 0.7850) |
| `results/final_model_decision.json` | unchanged (threshold 0.18) |
| File deletion check | none — transformer script removed after use |

## 3. Issues / caveats

- **Constants moved inside `main()`** in most scripts (e.g. `MODELS`,
  `THRESHOLDS` grids) — harmless since no module imports these scripts;
  call-free constants that preceded the first executable statement were
  kept top-level where possible.
- **Line endings:** transformed files were written with LF (originally
  mixed CRLF/LF) — cosmetic only.
- **Not done (per scope):** empty-stub removal, metric-helper
  consolidation, restructuring — still pending owner approval.
- `.git` was initialized briefly to verify `.gitignore` and then
  **removed** — the workspace remains a non-git directory, ready for
  `git init` + push whenever you choose.
