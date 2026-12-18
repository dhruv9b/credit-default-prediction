# Logistic Regression — Baseline Results

## 1. Model Configuration

- Model: Logistic Regression
- Preprocessing: Linear preprocessing pipeline
- Categorical features: One-hot encoded
- Numerical features: StandardScaler
- Repayment status features: Passed through without scaling
- Regularization: L2 (scikit-learn default)
- C: 1.0 (default)
- Maximum iterations: 1000
- Random state: 42

## 2. Dataset

- Dataset: UCI Default of Credit Card Clients
- Training samples: 21,000
- Validation samples: 4,500
- Test samples: 4,500
- Input features before preprocessing: 23
- Features after preprocessing: 29
- Default prevalence: Approximately 22.12%

## 3. Validation Performance

| Metric | Result |
|---|---:|
| Accuracy | 0.8084 |
| ROC-AUC | 0.7143 |
| PR-AUC (Average Precision) | 0.5032 |
| Default precision (threshold 0.5) | 0.6905 |
| Default recall (threshold 0.5) | 0.2422 |
| Default F1-score (threshold 0.5) | 0.3586 |

## 4. Confusion Matrix

| | Predicted Non-default | Predicted Default |
|---|---:|---:|
| Actual Non-default | 3397 | 108 |
| Actual Default | 754 | 241 |

## 5. Threshold Analysis

| Threshold | Precision | Recall | F1-score |
|---|---:|---:|---:|
| 0.7 | 0.7761 | 0.0523 | 0.0979 |
| 0.6 | 0.7514 | 0.1337 | 0.2270 |
| 0.5 | 0.6905 | 0.2422 | 0.3586 |
| 0.4 | 0.6389 | 0.3698 | 0.4685 |
| 0.3 | 0.5637 | 0.4533 | 0.5025 |
| 0.2 | 0.3205 | 0.6945 | 0.4386 |

## 6. Initial Observations

- The model achieves a ROC-AUC of approximately 0.7143.
- Default recall is low at the standard 0.5 threshold.
- Lowering the threshold increases recall but also increases false positives.
- Threshold 0.3 achieves the highest F1-score among the tested thresholds.
- Recent repayment status (especially PAY_0) has a strong positive coefficient.
- LIMIT_BAL and payment amounts generally have negative coefficients.

## 7. Limitations

- Logistic Regression assumes a linear relationship between input features and log-odds.
- Correlated repayment status features can affect coefficient stability.
- The model may not capture complex nonlinear relationships and interactions.
- The final classification threshold has not yet been selected using business costs.
- Test-set performance has not yet been evaluated.

## 8. Conclusion

This Logistic Regression model establishes the initial baseline for credit default prediction. It provides an interpretable reference model, but its relatively low default recall indicates room for improvement.

Future models will be compared against this baseline using consistent validation data and evaluation metrics.