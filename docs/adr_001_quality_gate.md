
# ADR 001 – Model Quality Gate

## Context

The seller lead scoring dataset is imbalanced, with only 280
closed deals among 2,655 leads in the frozen forward holdout.

The business also has a limited capacity of 60 sales calls
per week, making effective lead prioritisation important.

## Decision

Use AUPRC as the primary model evaluation metric and retain
ROC-AUC as a secondary metric.

Require the lower bound of the 90% bootstrap confidence
interval for AUPRC to be at least 0.150.

Only forward-split evaluation is eligible for the quality gate,
as it better represents future deployment conditions.

## Alternatives Considered

Accuracy was rejected because predicting the majority class
could achieve approximately 89.5% accuracy without identifying
any successful leads.

ROC-AUC was retained as a secondary metric because it measures
ranking ability but does not directly emphasise precision
among positive predictions.

## Results

- Forward AUPRC: 0.175247
- AUPRC baseline: 0.105461
- Lower confidence bound: 0.153621
- Required threshold: 0.150000
- Quality gate result: PASS

## Consequences

The quality gate accounts for uncertainty rather than relying
only on the point estimate.

However, the model passes by a narrow margin, meaning that
future changes could fail the gate even with relatively small
performance reductions.

A passing gate does not guarantee successful business outcomes.
Continued monitoring and human oversight remain necessary.
