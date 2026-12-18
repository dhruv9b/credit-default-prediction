# Credit Card Default Prediction

End-to-end machine-learning study of credit-card default prediction on the
**UCI Default of Credit Card Clients** dataset, covering data cleaning,
feature engineering with controlled ablations, seven model families,
repeated cross-validation, probability calibration, SHAP explainability,
financial cost-based threshold analysis, and a frozen final model with a
one-time test-set evaluation.

---

## 1. Problem statement

Given a customer's credit limit, billing and payment history, and
demographic attributes, predict whether they will **default on their credit
card payment in the next month**. Default prediction is a core credit-risk
task: it drives approval decisions, credit-limit setting, collections
strategy, and portfolio provisioning. Because defaulters are the minority
class (~22%), the study emphasises ranking quality (ROC-AUC, PR-AUC) and
cost-sensitive thresholds rather than raw accuracy.

## 2. Dataset

- **Source:** UCI Machine Learning Repository — *Default of Credit Card
  Clients* (I-Cheng Yeh and Che-hui Lien, 2016).
  <https://archive.ics.uci.edu/ml/datasets/default+of+credit+card+clients>
- **30,000 observations**, 23 predictor features (plus `ID` and the binary
  target `default payment next month`).
- **Positive-class prevalence ≈ 22.12%** — moderate class imbalance.
- The raw `.xls` file lives in `data/raw/` and is **not redistributed** with
  this repository; download it from UCI.

## 3. Methodology

- **Split:** stratified 70/15/15 train/validation/test
  (`src/preprocessing/split_data.py`, `random_state=42`) → 21,000 / 4,500 /
  4,500 observations.
- **Cleaning:** `EDUCATION` codes {0,5,6}→4, `MARRIAGE` 0→3
  (`clean_categorical_features`).
- **Preprocessing factory:** `build_preprocessor(model_type, feature_set)`
  returns a fresh `Pipeline` per call — categorical one-hot encoding,
  numerical passthrough (tree) or standard scaling (linear), and optional
  feature engineering. Feature sets: `original` (29), `repayment` (34),
  `utilization` (38), `combined` (43) transformed columns.
- **Leakage control:** preprocessing is fitted only inside each training
  fold; out-of-fold predictions are used for calibration and threshold
  selection; the test set was accessed exactly once, for final reporting.

## 4. Models and experiments

| Model | Validation ROC-AUC | Val PR-AUC | Val F1 @0.5 |
|---|---|---|---|
| Logistic Regression | 0.714 | 0.503 | 0.359 |
| Tuned Decision Tree | 0.756 | 0.521 | 0.469 |
| Tuned Random Forest | 0.775 | 0.551 | 0.454 |
| Tuned XGBoost | 0.780 | 0.551 | 0.465 |
| Tuned LightGBM | 0.777 | 0.549 | 0.471 |
| Tuned CatBoost | 0.778 | 0.552 | 0.462 |
| **XGBoost + utilization features (final)** | **0.787** | **0.561** | **0.465** |

(Tables from `results/model_comparison.csv`, `tuned_model_comparison.csv`,
and repeated-OOF evaluation — see `results/`.)

All tree models were grid-searched then regularization-tuned under 3-fold
stratified CV; LightGBM and CatBoost grids were audited to remove
ineffective parameters (`subsample_freq`, `bagging_temperature`,
`min_data_in_leaf`).

## 5. Feature engineering

- **Repayment features (5):** `delay_month_count`, `severe_delay_count`,
  `max_delay_status`, `recent_delay_count`, `older_delay_count` from the
  six `PAY_*` columns.
- **Utilization features (9):** per-month `utilization_i` ratios plus
  `avg_utilization`, `max_utilization`, `min_utilization`.
- Controlled experiments (`experiments/07–09`) showed repayment features
  were ~neutral, while utilization features gave a small but consistent
  gain for both XGBoost and CatBoost. An ablation confirmed utilization
  alone (38 features) matched or beat the combined set (43), so the final
  model uses **utilization-only**.

## 6. Evaluation methodology

- **Repeated stratified CV:** 5 folds × 3 repeats (seeds 42/43/44), 15 fits
  per model, identical folds across models — `src/evaluation/repeated_oof_comparison.py`.
- **Out-of-fold predictions:** averaged over repeats → one probability per
  training observation.
- **Metrics:** ROC-AUC, PR-AUC (`average_precision`), threshold metrics,
  Brier, log-loss, ECE (10 uniform-width bins).
- **Calibration:** sigmoid (Platt on log-odds) and isotonic fitted on OOF
  predictions only — both found unnecessary; raw probabilities already
  well-calibrated (ECE ≈ 0.012).
- **Threshold selection:** cost-based on OOF only; validation used
  descriptively.

## 7. Explainability (SHAP)

`src/evaluation/shap_global_explainability.py` and
`shap_local_explainability.py` use `shap.TreeExplainer` on the frozen
XGBoost model. SHAP values are on the **raw margin / log-odds** scale for
the positive class (verified by reconstruction, error ~1e-6).

- **Global:** `PAY_0` (most recent repayment status) dominates
  (mean |SHAP| ≈ 0.47, ~4× the next feature); utilization features
  contribute meaningfully (`avg_utilization` rank 15).
- **Local:** waterfall plots explain individual customers — e.g. the
  high-risk example is driven almost entirely by recent payment delays.

## 8. Business cost analysis

Three **hypothetical, illustrative** INR scenarios (not measured bank
losses):

| Scenario | FN cost | FP cost |
|---|---|---|
| Conservative | ₹10,000 | ₹2,000 |
| Balanced | ₹20,000 | ₹2,000 |
| High-risk | ₹40,000 | ₹2,000 |

Threshold sweeps (`src/evaluation/financial_cost_analysis.py`,
`financial_cost_high_risk_refinement.py`) showed the cost-optimal
threshold falls as FN cost rises (0.18 → 0.10 → ~0.044). At the extreme
ratio the model degenerates toward flagging everyone — a reminder that
cost-optimal ≠ accuracy-optimal.

## 9. Final model and test results

**Frozen model** (`models/xgboost_utilization_only.joblib`,
`results/final_model_decision.json`):

- XGBoost: `n_estimators=300, learning_rate=0.03, max_depth=4,
  subsample=0.8, colsample_bytree=0.8, gamma=0.5, reg_alpha=1,
  reg_lambda=10, objective=binary:logistic`
- Utilization-only preprocessing (38 features), raw probabilities
- **Operating threshold: 0.18** — `predicted_default = p >= 0.18`
  (selected on OOF under the conservative scenario + practical
  screening rationale; validation never used for selection)

**One-time test evaluation** (n=4,500, prevalence 22.1%):

| Metric | Validation | Test |
|---|---|---|
| ROC-AUC | 0.7871 | **0.7850** |
| PR-AUC | 0.5605 | **0.5661** |
| Accuracy | 0.716 | 0.707 |
| Precision | 0.417 | 0.406 |
| Recall | 0.713 | **0.701** |
| F1 | 0.526 | 0.514 |
| Brier / LogLoss / ECE | 0.135/0.427/0.012 | 0.134/0.426/0.011 |

Test confusion matrix @0.18: **TN=2484, FP=1020, FN=298, TP=698**
(specificity 0.709, FPR 0.291, FNR 0.299).

**Hypothetical test costs:** conservative ₹50.2L, balanced ₹80.0L,
high-risk ₹139.6L (vs all-default ₹70.1L). Note the model at t=0.18 is
*not* cost-optimal under balanced/high-risk assumptions — 0.18 was
chosen as the defensible conservative/middle operating point.

## 10. Limitations

- Single historical Taiwanese credit-card dataset; limited external
  validity — no temporal or external-bank validation.
- No EAD/LGD/recovery or customer-profitability data; all costs are
  hypothetical flat amounts.
- Threshold 0.18 depends on business policy and assumed cost ratios.
- The model captures associations, not causal relationships.
- Fairness, regulatory, and production validation would be required
  before any real credit decision.

## 11. Project structure

```
├── data/raw/                  UCI dataset (.xls, not redistributed)
├── src/
│   ├── data/                  EDA & inspection scripts
│   ├── preprocessing/         split_data, preprocess factory, feature_engineering
│   ├── models/                per-algorithm train/tune/analyze (+ compare_*)
│   └── evaluation/            calibration, OOF CV, SHAP, cost analysis, final eval
├── experiments/               07–09 controlled feature-set experiments
├── models/                    saved .joblib pipelines (incl. frozen artifact)
├── results/                   all metrics, CSVs, figures, decision records
├── tests/                     pytest suite (54 tests)
└── requirements.txt
```

## 12. Reproducibility

Windows PowerShell:

```powershell
cd D:\Projects\credit_default_prediction
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

```powershell
# run tests (fast, hermetic)
python -m pytest tests/

# reproduce the FINAL evaluation only (cheap, uses frozen artifact)
python -m src.evaluation.final_test_evaluation
```

Training/tuning experiments are run individually via
`python -m src.models.<algo>.<script>` — there is no orchestrator, and each
script executes its full experiment on invocation (grid searches take
minutes to hours). See `results/final_project_audit_report.md` for known
reproducibility caveats (unpinned deps, import-time execution).

## 13. Conclusion

The study converged on a compact, explainable model: XGBoost over 38
utilization-engineered features, raw probabilities, threshold 0.18.
Repeated CV showed it marginally ahead of LightGBM/CatBoost, SHAP
confirmed repayment status dominates predictions, and calibration
analysis showed no recalibration was needed. Test-set performance
(ROC-AUC 0.785, recall 0.70 at the operating threshold) is consistent
with validation — but all business conclusions remain contingent on real
cost parameters and out-of-sample validation this dataset cannot provide.
