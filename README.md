# Predictive Customer Churn Model for a Telecom Company

Predicts which telecom customers are likely to cancel within 30 days, using a synthetic dataset of 320 customers.

## Results (test set, used once)

| Model | ROC-AUC | PR-AUC | Brier |
|---|---|---|---|
| Constant baseline | 0.500 | 0.125 | 0.114 |
| Contract-group baseline | 0.791 | 0.307 | 0.095 |
| Logistic Regression | 0.743 | 0.436 | 0.210 |

At threshold 0.50 (chosen on the validation set): precision 0.24, recall 0.75, F1 0.364.

## Approach
- Used the provided train / validation / test split (192 / 64 / 64).
- Audited the 8 blank `total_charges_usd` values: all belong to zero-tenure customers (no bill yet), handled with an explicit rule and an `is_zero_tenure` flag.
- Built features: `charges_per_tenure`, `service_count`, `is_zero_tenure`.
- Compared logistic regression, random forest and gradient boosting in scikit-learn pipelines (imputation, one-hot encoding, scaling) with 3-fold stratified CV on train only.
- Chose the threshold on validation and evaluated the test set once.
- Explained predictions with coefficients and permutation importance.
- Explained predictions with coefficients, permutation importance and SHAP.

## Key findings
- Monthly contracts, more failed payments and shorter tenure go with higher predicted churn.
- Logistic regression ranks churners best (PR-AUC), but the simple contract baseline has higher ROC-AUC and better Brier score, so the model is not clearly better than a contract-based rule.
- Probabilities are inflated by `class_weight="balanced"`, so use them for ranking, not as exact risks.

## Limitations
- Validation and test sets have only 9 and 8 churners, so all comparisons are noisy.
- Results are associations in synthetic data, not causes of churn.

## Files
- `churn-prediction-synthetic.ipynb`: full analysis
- `customers.csv`: input data
- `predictions.csv`: predicted churn probability per customer
- `metrics.json`: validation and test metrics

## How to run
Open the notebook in Google Colab, upload `customers.csv`, then choose Runtime → Run all.
