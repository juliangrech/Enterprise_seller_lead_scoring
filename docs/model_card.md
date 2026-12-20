# Model Card – Seller Lead Scoring

## Intended Use
The model ranks seller leads according to their probability of
closing a deal within 90 days. It supports the prioritisation of
60 sales calls per week, with final decisions made by humans.

### Prohibited Uses

The model must not be used as the sole basis for accepting
or rejecting sellers.

Predictions must not be treated as guarantees of successful
sales or used to replace human judgement.

The model is intended to support sales call prioritisation,
not to make autonomous decisions about sellers.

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

## Rollback Procedure

MLflow manages champion and challenger aliases.

If a newly promoted model causes operational or performance
issues, an authorised engineer should:

1. Identify the previous approved model version in MLflow.
2. Reassign the champion alias to the previous version.
3. Reload the model in the registry-backed prediction process.
4. Verify that the champion alias points to the correct version.
5. Compare predictions with previously recorded reference outputs.
6. Document the incident and the reason for rollback.

For the current experiment, version 1 is the approved version
to restore following a problematic promotion of version 2.

The following Python code restores and verifies version 1:

```python
import mlflow
from mlflow import MlflowClient

mlflow.set_tracking_uri("http://localhost:5000")
client = MlflowClient()

client.set_registered_model_alias(
    "seller_lead_scoring", "champion", "1"
)

version = client.get_model_version_by_alias(
    "seller_lead_scoring", "champion"
)

assert version.version == "1"
print("Active champion:", version.version)
```

Expected output: Active champion: 1

A controlled rollback experiment successfully switched from
version 1 to version 2 and restored version 1, reproducing
the original five reference predictions.

The registry-backed rollback was demonstrated experimentally.
The existing batch scoring pipeline requires separate
verification before claiming a production rollback.

Model promotion and rollback require human approval.

## Peer Review

### Manager Perspective

The model card provides evaluation metrics but does not
quantify the expected number of successful leads from the
60 weekly sales calls.

Evaluating precision@60 would provide additional evidence
of the model's practical business value.

### Regulator Perspective

The original model card explained its intended use and
human oversight but did not explicitly define prohibited uses.

### Engineer Perspective

The original model card demonstrated a successful rollback
but lacked practical instructions for restoring the previous
champion and verifying the restored version.

### Changes Following Peer Review

The reviewer identified the engineer on call as the
stakeholder least supported by the original model card.

Following this feedback, the model card was updated with
a step-by-step rollback procedure, an MLflow restoration
example and model version verification instructions.

A prohibited uses section was also added to address the
regulator's concerns.

The manager's suggestion remains a future evaluation
improvement.

