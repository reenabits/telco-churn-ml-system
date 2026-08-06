# Churn Model Evaluation Report

Generated: 2026-07-30T05:00:42.288298+00:00

## Data split
- Train: 4930 rows
- Validation: 1056 rows
- Test: 1057 rows

## Validation metrics (used for promotion decision)

| Metric | Baseline (LogReg) | Candidate (RandForest) |
|---|---|---|
| ROC AUC | 0.8497 | 0.8479 |
| PR AUC | 0.6504 | 0.6426 |
| Accuracy | 0.7443 | 0.7557 |
| Precision | 0.5110 | 0.5252 |
| Recall | 0.8321 | 0.8179 |
| F1 | 0.6332 | 0.6397 |
| Log Loss | 0.4980 | 0.4872 |

## Held-out test metrics (reported, not used for the decision)

| Metric | Baseline (LogReg) | Candidate (RandForest) |
|---|---|---|
| ROC AUC | 0.8433 | 0.8378 |
| PR AUC | 0.6676 | 0.6727 |
| Accuracy | 0.7465 | 0.7663 |
| Precision | 0.5154 | 0.5436 |
| Recall | 0.7722 | 0.7544 |
| F1 | 0.6182 | 0.6319 |

## Promotion decision

**Rule:** `promote if candidate_auc >= 0.8 AND delta >= -0.01`

- Candidate validation AUC: 0.8479
- Baseline validation AUC: 0.8497
- Delta: -0.0018

- Candidate val AUC 0.8479 >= minimum bar 0.8
- Candidate vs baseline delta -0.0018 within allowed regression of 0.01

**Decision: PROMOTE candidate to production**
