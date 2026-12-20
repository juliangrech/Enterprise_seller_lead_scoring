import argparse
import os
import subprocess

import mlflow
import mlflow.pyfunc

from .config import CONFIG, SEED, N_BOOT
from .evaluate import load_labelled, verify_holdout, evaluate
from .splits import split_masks


class LeadScore(mlflow.pyfunc.PythonModel):
    def __init__(self, artifact):
        self.artifact = artifact

    def predict(self, context, model_input, params=None):
        from lead_scoring.model import predict_model

        return predict_model(self.artifact, model_input)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["random", "forward"],
                        default="forward")
    parser.add_argument("--train-start", default=None)
    args = parser.parse_args()

    mlflow.set_tracking_uri(
        os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    )
    mlflow.set_experiment("seller_lead_scoring")

    leads = load_labelled()
    masks = split_masks(leads)
    verify_holdout(leads, masks)

    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True
    ).strip()

    dirty = bool(subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=no"],
        text=True
    ).strip())

    with mlflow.start_run() as run:
        results, artifact = evaluate(
            leads, masks, args.split, args.train_start
        )

        threshold = CONFIG["gate"]["threshold"]

        passed = (
            args.split == "forward"
            and results["auprc_lower"] >= threshold
        )

        mlflow.log_params({
            "split": args.split,
            "train_start": results["train_start"],
            "fit_rows": results["fit_rows"],
            "evaluation_rows": results["evaluation_rows"],
            "seed": SEED,
            "bootstrap_samples": N_BOOT,
            "gate_threshold": threshold,
            **CONFIG["model"]
        })

        mlflow.log_metrics({
            key: value for key, value in results.items()
            if key.startswith(("auprc", "roc_auc"))
        })

        mlflow.set_tags({
            "git_commit": commit,
            "git_dirty": str(dirty).lower(),
            "data_sha256": results["data_sha256"],
            "holdout_sha256": results["holdout_sha256"],
            "evaluation_sha256": results["evaluation_sha256"],
            "gate_passed": str(passed).lower()
        })

        logged = mlflow.pyfunc.log_model(
            name="model",
            python_model=LeadScore(artifact)
        )

        mlflow.set_tag("model_uri", logged.model_uri)

        print(results)
        print("Gate passed:", passed)
        print("Run ID:", run.info.run_id)


if __name__ == "__main__":
    main()