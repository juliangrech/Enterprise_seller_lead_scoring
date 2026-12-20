"""Entry 2: reproducible time-aware evaluation and frozen CI quality gate."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from .config import CONFIG, ROOT, SEED, N_BOOT, CI, CLOSE_HORIZON_DAYS
from .features import asof_events, page_history
from .model import train_model, predict_model
from .splits import split_masks
from .train import boot_ap, load_funnel

FINGERPRINT_COLUMNS = ["mql_id", "first_contact_date", "landing_page_id",
                       "origin", "won_date", "closed"]


def load_labelled():
    leads = load_funnel().copy()
    required = set(FINGERPRINT_COLUMNS) - {"closed"}
    if not required.issubset(leads.columns):
        raise ValueError(f"Missing columns: {required - set(leads.columns)}")
    if leads.empty or leads["mql_id"].isna().any() or leads["mql_id"].duplicated().any():
        raise ValueError("Empty dataset or missing/duplicate lead IDs")
    if leads[["landing_page_id", "origin"]].isna().any().any():
        raise ValueError("Missing landing page or origin")
    for col in ("first_contact_date", "won_date"):
        leads[col] = pd.to_datetime(leads[col], errors="raise")
    if leads.first_contact_date.isna().any():
        raise ValueError("Missing contact date")
    if {"sr_id", "sdr_id"} & set(leads.columns):
        raise ValueError("Employee identifiers must be dropped")
    leads = leads.sort_values(["first_contact_date", "mql_id"]).reset_index(drop=True)
    days = (leads.won_date - leads.first_contact_date).dt.days
    leads["closed"] = (days <= CLOSE_HORIZON_DAYS).astype(int)
    return leads


def fingerprint(rows):
    # Stable content hash rather than a parquet-file hash (metadata may differ).
    frame = rows[FINGERPRINT_COLUMNS].sort_values("mql_id")
    payload = frame.to_csv(index=False, lineterminator="\n",
                           date_format="%Y-%m-%dT%H:%M:%S", na_rep="<missing>")
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def verify_holdout(leads, masks):
    holdout = leads.loc[masks["test"]]
    gate = CONFIG.get("gate", {})
    actual = fingerprint(holdout)
    if gate.get("holdout_sha256") != actual:
        raise ValueError(f"Frozen holdout fingerprint mismatch: {actual}")
    if gate.get("holdout_start") != CONFIG["splits"]["validation_end"]:
        raise ValueError("Holdout start and split configuration disagree")
    return actual


def evaluate(leads, masks, split, train_start=None):
    y = leads["closed"]
    if split == "forward":
        fit = masks["train"] | masks["validation"]
        score = masks["test"]
        if train_start:
            fit = fit & (leads.first_contact_date >= pd.Timestamp(train_start))
        prior_mask = masks["train"] & fit
        if not prior_mask.any():
            prior_mask = fit
    else:
        eligible = leads.index[masks["train"] | masks["validation"] | masks["test"]]
        fit_ids, score_ids = train_test_split(
            eligible, test_size=int(masks["test"].sum()),
            random_state=SEED, stratify=y.loc[eligible])
        fit = pd.Series(leads.index.isin(fit_ids), index=leads.index)
        score = pd.Series(leads.index.isin(score_ids), index=leads.index)
        prior_mask = fit
    if y.loc[fit].nunique() != 2 or y.loc[score].nunique() != 2:
        raise ValueError("Both classes are needed in fit and evaluation partitions")
    base = float(y.loc[prior_mask].mean())
    X = page_history(asof_events(leads), base)
    artifact = train_model(X, y, fit)
    p = predict_model(artifact, X.loc[score])
    labels = y.loc[score].to_numpy()
    ap, lo, hi, _ = boot_ap(labels, p)
    roc = roc_auc_score(labels, p)
    rng = np.random.default_rng(SEED)
    roc_samples = []
    for _ in range(N_BOOT):
        idx = rng.integers(0, len(labels), len(labels))
        if np.unique(labels[idx]).size == 2:
            roc_samples.append(roc_auc_score(labels[idx], p[idx]))
    roc_lo, roc_hi = np.percentile(roc_samples, CI)
    metrics = {
        "auprc": float(ap), "auprc_lower": float(lo), "auprc_upper": float(hi),
        "roc_auc": float(roc), "roc_auc_lower": float(roc_lo),
        "roc_auc_upper": float(roc_hi), "auprc_baseline": float(labels.mean()),
        "roc_auc_baseline": 0.5,
    }
    details = {
        "split": split, "train_start": train_start or CONFIG["splits"]["window_start"],
        "fit_rows": int(fit.sum()), "evaluation_rows": int(score.sum()),
        "evaluation_closed": int(labels.sum()), "data_sha256": fingerprint(leads),
        "holdout_sha256": fingerprint(leads.loc[masks["test"]]),
        "evaluation_sha256": fingerprint(leads.loc[score]),
        **metrics,
    }
    return details, artifact


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["freeze", "validate", "compare", "gate"])
    args = parser.parse_args()
    leads = load_labelled()
    masks = split_masks(leads)
    if args.command == "freeze":
        config_path = ROOT / "config" / "config.yaml"
        config = yaml.safe_load(config_path.read_text())
        if config["gate"]["holdout_sha256"] not in ("UNFROZEN", None):
            raise SystemExit("Holdout already frozen; refusing to overwrite its fingerprint")
        config["gate"]["holdout_sha256"] = fingerprint(leads.loc[masks["test"]])
        config_path.write_text(yaml.safe_dump(config, sort_keys=False))
        print("Frozen holdout:", config["gate"]["holdout_sha256"])
        print("Rows:", int(masks["test"].sum()))
        return
    verify_holdout(leads, masks)
    if args.command == "validate":
        print(f"VALIDATION PASS: {len(leads)} leads, {masks['test'].sum()} frozen holdout")
        return
    output = Path(ROOT / "artifacts")
    output.mkdir(exist_ok=True)
    if args.command == "compare":
        results = [evaluate(leads, masks, split)[0] for split in ("random", "forward")]
        (output / "entry2_splits.json").write_text(json.dumps(results, indent=2) + "\n")
        print(json.dumps(results, indent=2))
    else:
        result, _ = evaluate(leads, masks, "forward")
        threshold = float(CONFIG["gate"]["threshold"])
        passed = result["auprc_lower"] >= threshold
        print(json.dumps(result, indent=2))
        print(f"GATE {'PASS' if passed else 'FAIL'}: "
              f"{result['auprc_lower']:.6f} vs {threshold:.6f}")
        raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
