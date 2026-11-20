# Batch scoring using the trained Seller Lead Scoring model
from pathlib import Path
import time

import joblib
import pandas as pd
import os

from .features import asof_events, page_history
from .model import predict_model
from .splits import split_masks
from .train import load_funnel
from .monitoring import record_batch
from .db import save_predictions
from .config import CLOSE_HORIZON_DAYS

ROOT = Path(__file__).resolve().parents[2]


def main():
    start = time.perf_counter()

    leads = load_funnel()
    masks = split_masks(leads)

    # Reconstruct the same historical features as training.
    days = (leads.won_date - leads.first_contact_date).dt.days
    closed = (days <= CLOSE_HORIZON_DAYS).astype(int)

    base_rate = float(closed[masks["train"]].mean())
    X = page_history(asof_events(leads), base_rate)

    artifact = joblib.load(ROOT / "models" / "logistic_regression.joblib")

    test = masks["test"]
    week_start = os.getenv("BATCH_WEEK_START")

    if week_start:
        start_date = pd.Timestamp(week_start)
        end_date = start_date + pd.Timedelta(days=7)

        test = (
            test
            & (leads["first_contact_date"] >= start_date)
            & (leads["first_contact_date"] < end_date)
        )
        print(f"Scoring week beginning {start_date.date()}")

    if not test.any():
        raise ValueError("No leads found for the selected batch")
    probabilities = predict_model(artifact, X.loc[test])

    results = leads.loc[test, ["mql_id", "first_contact_date"]].copy()

    results["probability_closed"] = probabilities
    results["origin"] = (
    leads.loc[test, "origin"]
    .astype("string")
    .fillna("(missing)")
    .to_numpy()
    )

    output_dir = ROOT / "artifacts"
    output_dir.mkdir(parents=True, exist_ok=True)

    results.to_csv(
        output_dir / "batch_predictions.csv",
        index=False
    )

    elapsed = time.perf_counter() - start
    record_batch(
    results,
    elapsed,
    ROOT / "models" / "logistic_regression.joblib",
    output_dir,
    )
    
    if os.getenv("DB_HOST"):
        save_predictions(
            results,
            ROOT / "models" / "logistic_regression.joblib",
        )
    else:
        print("PostgreSQL logging disabled for local run")

    print(f"Scored {len(results)} leads")
    print(f"Total time: {elapsed:.3f} seconds")
    print(f"Throughput: {len(results)/elapsed:.1f} leads/second")
    print("Saved artifacts/batch_predictions.csv")


if __name__ == "__main__":
    main()
