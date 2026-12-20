# Model Card – Seller Lead Scoring

## Intended Use
The model ranks seller leads according to their probability of
closing a deal within 90 days. It supports the prioritisation of
60 sales calls per week, with final decisions made by humans.

## Data and Model
The project uses the Olist marketing funnel dataset containing
8,000 leads. The champion is a logistic regression model trained
using historical data from January to March 2018.

The frozen forward holdout contains 2,655 leads, including
280 closed deals.

## Evaluation
- Champion: Version 1
- Challenger: Version 2
- Champion AUPRC: 0.175
- AUPRC baseline: 0.105
- AUPRC 90% confidence interval: [0.154, 0.204]
- ROC-AUC: 0.670
- Quality gate: AUPRC lower confidence bound >= 0.150
- Gate result: Passed

AUPRC was selected because closed deals represent a minority
of the dataset and sales call capacity is limited.

## Limitations
- Historical data may not represent future seller behaviour.
- Changes in lead origins may affect model performance.
- Class imbalance makes accuracy an unsuitable primary metric.
- Outcomes require a 90-day observation window.
- Small weekly samples can produce unreliable metrics.
- Predictions do not establish that calling a seller causes
  a successful conversion.

## Monitoring and Retraining
Monitor origin PSI and AUPRC weekly.

Investigate PSI values of 0.20 or above and classify values
of 0.25 or above as severe drift.

Investigate AUPRC below 0.15 for two consecutive complete
weeks containing at least 200 leads each.

Performance monitoring must account for the 90-day delay
in observing outcomes. Retraining should follow investigation
and a successful quality gate, rather than occur automatically.

## Rollback
MLflow manages champion and challenger aliases.

A rollback experiment successfully switched from version 1
to version 2 and restored version 1, reproducing the original
predictions.

Model promotion and rollback require human approval.
