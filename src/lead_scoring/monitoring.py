import hashlib
from datetime import datetime, timezone

from prometheus_client import (
    CollectorRegistry,
    Counter,
    Gauge,
    generate_latest,
)


def record_batch(results, elapsed, model_path, output_dir):
    """Record prediction logs and Prometheus metrics."""

    version = hashlib.sha256(
        model_path.read_bytes()
    ).hexdigest()[:12]

    # Log every prediction with its model version.
    log = results[
        ["mql_id", "probability_closed", "origin"]
    ].copy()

    log["model_version"] = version
    log["scored_at_utc"] = datetime.now(
        timezone.utc
    ).isoformat()

    log.to_json(
        output_dir / "prediction_log.jsonl",
        orient="records",
        lines=True,
    )

    registry = CollectorRegistry()

    predictions = Counter(
        "lead_scoring_predictions",
        "Number of leads scored in the latest batch",
        registry=registry,
    )
    predictions.inc(len(results))

    duration = Gauge(
        "lead_scoring_batch_duration_seconds",
        "Elapsed time for the latest batch",
        registry=registry,
    )
    duration.set(elapsed)

    throughput = Gauge(
        "lead_scoring_batch_throughput_leads_per_second",
        "Batch scoring throughput",
        registry=registry,
    )
    throughput.set(len(results) / elapsed)

    origins = Gauge(
        "lead_scoring_input_origin_count",
        "Lead count by marketing origin",
        ["origin"],
        registry=registry,
    )

    for origin, count in results["origin"].value_counts().items():
        origins.labels(origin=str(origin)).set(count)

    model_info = Gauge(
        "lead_scoring_model_info",
        "Model version used for scoring",
        ["version"],
        registry=registry,
    )
    model_info.labels(version=version).set(1)

    (output_dir / "batch_metrics.prom").write_bytes(
        generate_latest(registry)
    )

    print(f"Monitoring saved for model {version}")
