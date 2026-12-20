import mlflow
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import average_precision_score
from .evaluate import load_labelled, verify_holdout
from .features import asof_events, page_history
from .splits import split_masks
from .config import ROOT

mlflow.set_tracking_uri("http://localhost:5000")

leads = load_labelled()
masks = split_masks(leads)
verify_holdout(leads, masks)

base_rate = leads.loc[masks["train"], "closed"].mean()
features = page_history(asof_events(leads), base_rate)

model = mlflow.pyfunc.load_model(
    "models:/seller_lead_scoring/1"
)

reference = leads.loc[
    masks["train"] | masks["validation"], "origin"
]

holdout = leads.loc[masks["test"]].copy()

holdout["score"] = model.predict(
    features.loc[masks["test"]]
)

holdout["week"] = (
    holdout["first_contact_date"]
    .dt.to_period("W-SUN")
    .dt.start_time
)


def psi(reference, current):
    categories = sorted(set(reference) | set(current))

    expected = reference.value_counts().reindex(
        categories, fill_value=0
    ).astype(float) + 0.5

    actual = current.value_counts().reindex(
        categories, fill_value=0
    ).astype(float) + 0.5

    expected /= expected.sum()
    actual /= actual.sum()

    return ((actual - expected) *
            np.log(actual / expected)).sum()


rows = []

for week, group in holdout.groupby("week"):
    rows.append({
        "week": week,
        "leads": len(group),
        "psi": psi(reference, group["origin"]),
        "auprc": average_precision_score(
            group["closed"], group["score"]
        ) if group["closed"].nunique() == 2 else np.nan,
        "baseline": group["closed"].mean()
    })

results = pd.DataFrame(rows)

output = ROOT / "artifacts"
output.mkdir(exist_ok=True)

results.to_csv(output / "weekly_drift.csv", index=False)

fig, axes = plt.subplots(2, 1, figsize=(10, 7),
                         sharex=True)

axes[0].plot(results["week"], results["psi"], marker="o")
axes[0].axhline(0.25, color="red", linestyle="--",
                label="Proposed alert threshold")
axes[0].set_ylabel("Origin PSI")
axes[0].legend()

axes[1].plot(results["week"], results["auprc"],
             marker="o", label="AUPRC")
axes[1].plot(results["week"], results["baseline"],
             linestyle="--", label="Baseline")
axes[1].set_ylabel("Model performance")
axes[1].set_xlabel("Week beginning")
axes[1].legend()

fig.suptitle("Seller Lead Scoring - Drift and Performance")
fig.autofmt_xdate()
fig.tight_layout()

fig.savefig(output / "weekly_drift.png", dpi=180)

print(results.to_string(index=False))