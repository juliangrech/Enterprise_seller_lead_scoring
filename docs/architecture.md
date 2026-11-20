# Enterprise Architecture — Seller Lead Scoring

## Business Layer

The sales team receives approximately 300 seller leads
per week and has capacity for 60 discovery calls.
The model prioritises leads according to their predicted
probability of closing a deal within 90 days.

The sales representative retains responsibility for
the final decision.

## Application Layer

- Python lead_scoring package
- Logistic Regression training pipeline
- Batch prediction pipeline
- Data validation and automated tests
- Prediction logging and monitoring

## Data Layer

- Olist marketing funnel dataset
- Historical CRM and marketplace records
- Processed Parquet datasets
- Trained Joblib model
- Batch predictions and JSONL prediction logs

The current prototype uses file-based storage.
A production system could integrate with a CRM database.

## Technology Layer

- Python 3.12
- Ubuntu 24.04 through WSL2
- Docker and Docker Compose
- Prometheus metrics collection
- Grafana monitoring dashboard
- Git version control


## Four-Layer Architecture Diagram

```mermaid
flowchart TD
    subgraph Business
        A[Sales Team]
        B[Human Decision: 60 Calls per Week]
        A --> B
    end

    subgraph Application
        C[Data Validation]
        D[Logistic Regression Training]
        E[Batch Scoring]
        C --> D --> E
    end

    subgraph Data
        F[Olist CRM and Marketplace Data]
        G[Processed Parquet Files]
        H[Model and Prediction Logs]
        I[Proposed Production CRM Database]
        F --> G
    end

    subgraph Technology
        J[Docker Containers]
        K[Prometheus]
        L[Grafana Dashboard]
        M[Git Version Control]
        K --> L
    end

    G --> C
    E --> H
    E --> A
    H --> K
    J -. Hosts .-> E
    I -. Future Integration .-> E
    L --> A
```

## Architecture Pattern Comparison

| Criterion | Batch Scoring | Online API |
|---|---|---|
| Execution | Scheduled weekly | On-demand predictions |
| Proposed latency budget | 60 seconds per weekly batch | 200 ms per request |
| Measured performance | 28,102 leads/second | Not benchmarked |
| Estimated compute cost per day | €0.00012 | €1.20 |
| Decision owner | Sales representative | Sales representative |
| Failure handling | Retry the batch or use arrival order | Retry the request or use manual prioritisation |
| Availability | Required when scoring | Continuously available |

### Cost Assumptions

Assume compute costs €0.05 per hour.

Batch scoring assumes one minute of allocated compute
per week, including startup overhead.

An online API assumes 24 hours of availability per day.

These are illustrative compute estimates, not measured
cloud costs. Storage, monitoring and database costs
are excluded from both estimates.

### Decision

Batch prediction with human oversight is selected because
the sales team operates a weekly call queue.

The monitored benchmark processed 2,655 leads in
approximately 0.0945 seconds, excluding container startup
and subsequent monitoring-file generation.

An always-running API would introduce additional
operational requirements without an established need
for immediate predictions.
