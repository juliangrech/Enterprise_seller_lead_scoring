import mlflow
import pandas as pd
import numpy as np
from mlflow import MlflowClient

from .evaluate import load_labelled, verify_holdout
from .features import asof_events, page_history
from .splits import split_masks

mlflow.set_tracking_uri("http://localhost:5000")
client = MlflowClient()
name = "seller_lead_scoring"


def score_champion():
    version = client.get_model_version_by_alias(name, "champion")
    run = client.get_run(version.run_id)

    leads = load_labelled()
    masks = split_masks(leads)
    verify_holdout(leads, masks)

    start = pd.Timestamp(run.data.params["train_start"])
    prior = masks["train"] & (leads.first_contact_date >= start)

    base_rate = leads.loc[prior, "closed"].mean()
    features = page_history(asof_events(leads), base_rate)

    model = mlflow.pyfunc.load_model(
        f"models:/{name}/{version.version}"
    )

    predictions = model.predict(
        features.loc[masks["test"]].head(5)
    )

    print("Serving version:", version.version)
    print("Predictions:", np.round(predictions, 6))

    return predictions


if __name__ == "__main__":
    try:
        print("Original champion")
        original = score_champion()

        print("\nSwitching to version 2")
        client.set_registered_model_alias(name, "champion", "2")
        score_champion()
    finally:
        client.set_registered_model_alias(name, "champion", "1")

    print("\nRolling back to version 1")
    restored = score_champion()

    np.testing.assert_allclose(original, restored)
    print("Rollback successful")