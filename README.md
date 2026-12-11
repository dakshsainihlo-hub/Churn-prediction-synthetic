# Predictive Telecom Customer Churn

## Compact scope
320 synthetic telecom snapshots with service/contract/charge features and complete 30-day churn labels (1 = subscription ended in days 1-30 after 2025-01-01). No real Kaggle customer records are bundled.

## Tasks
1. Audit blanks in total_charges_usd for zero-tenure customers. Build charges-per-tenure with an explicit zero-tenure rule; compute service count. Do not treat missing total charges as an observed zero without explanation.
2. Compare the supplied contract-group probability baseline with logistic regression, Random Forest and boosted trees. Fit imputation, one-hot encoding and scaling inside a training pipeline.
3. Use stratified cross-validation inside training only, reducing fold count if class counts require it. Set thresholds on validation, report test ROC-AUC, PR-AUC, precision, recall, F1 and Brier score. Include constant-base-rate baseline.
4. Explain predictions using model coefficients/permutation importance or optional SHAP. Associations do not establish causes of churn or the benefit of contract offers.

## Splits and submission
192 training, 64 validation, 64 test accounts, no repeated people. Exclude customer_id, snapshot_date, split and churn_30d from X. Labels are for self-evaluation and test is used once. Report segment counts and avoid broad claims from small groups. No real demographic attributes, retention outcomes, live CRM integration or production certification are included.
## Dataset substitution
This pack uses original synthetic teaching data instead of the named external dataset in the project brief. It supports a compact learning exercise, not the original dataset's scale or empirical claims. Optional model packages may require internet to install. No model weights or real user records are bundled.


## Setup and submission
Extract the ZIP. Python 3.10+ is sufficient for `python baseline.py`, which produces predictions and evaluation metrics locally. Starter code is intentionally a baseline: complete the modeling and analysis tasks yourself. Optional packages: `python -m pip install -r requirements.txt`. Submit runnable code/notebook, prediction CSV, validation/test metrics and a short error analysis. No cloud account, paid API or instructor files are needed.

All records are synthetic educational examples. The compact data supports baseline exercises, not production validation, claimed ROI or large-model training. Original data/code/text are released under CC0 1.0; dependencies retain their own licenses.
