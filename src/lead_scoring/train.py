from pathlib import Path
import hashlib
import json
import os
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from .features import asof_events, page_history
from .model import train_model, predict_model
from .splits import split_masks

from .config import (
    SEED, N_BOOT, CI, KAGGLE_HANDLE,
    CLOSE_HORIZON_DAYS
)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("DATASETS_TASKS_DATA", PROJECT_ROOT / "data"))
RAW = DATA_DIR / "raw" / "olist_funnel"
PROCESSED = DATA_DIR / "processed"


def get_raw(filename: str) -> Path:
    local = RAW / filename
    if local.exists():
        return local
    import kagglehub
    return Path(kagglehub.dataset_download(KAGGLE_HANDLE, path=filename))


def load_funnel() -> pd.DataFrame:
    """Match the notebook's lead loading, including employee-ID removal."""
    cache = PROCESSED / "12_leads.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    RAW.mkdir(parents=True, exist_ok=True)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    mql = pd.read_csv(get_raw("olist_marketing_qualified_leads_dataset.csv"),
                      parse_dates=["first_contact_date"])
    deals = pd.read_csv(get_raw("olist_closed_deals_dataset.csv"),
                        parse_dates=["won_date"])
    deals = deals.drop(columns=["sdr_id", "sr_id"])
    df = mql.merge(deals, on="mql_id", how="left", validate="one_to_one")
    df["origin"] = df.origin.fillna("(missing)")
    df = df.sort_values(["first_contact_date", "mql_id"], kind="stable").reset_index(drop=True)
    df.to_parquet(cache)
    return df

def ap_fast(yv, s):
    """Unchanged notebook formula for average precision with tied scores."""
    o = np.argsort(-s, kind="mergesort"); ys, ss = yv[o], s[o]
    tp = np.cumsum(ys); fp = np.cumsum(1 - ys)
    last = np.r_[np.flatnonzero(np.diff(ss)), len(ss) - 1]
    tps, fps = tp[last], fp[last]
    rec = tps / tps[-1]
    return float(np.sum(np.diff(np.r_[0, rec]) * tps / (tps + fps)))


def boot_ap(y_true, score, n=N_BOOT, seed=SEED):
    """Unchanged notebook formula and resampling seed for 90% AUPRC interval."""
    r = np.random.default_rng(seed); yv, s = np.asarray(y_true, dtype=float), np.asarray(score, dtype=float)
    out = np.array([ap_fast(yv[i], s[i]) for i in (r.integers(0, len(yv), len(yv)) for _ in range(n))])
    return average_precision_score(yv, s), *np.percentile(out, CI), out


def main():
    start = time.perf_counter()
    leads = load_funnel()
    dtc = (leads.won_date - leads.first_contact_date).dt.days
    leads["closed"] = (dtc <= CLOSE_HORIZON_DAYS).astype(int)

    masks = split_masks(leads)
    tr = masks["train"]
    va = masks["validation"]
    te = masks["test"]
    refit = tr | va
    y = leads["closed"]

    base_rate = float(y[tr].mean())
    X = page_history(asof_events(leads), base_rate)
    train_start = time.perf_counter()
    artifact = train_model(X, y, refit)
    train_seconds = time.perf_counter() - train_start
    probabilities = predict_model(artifact, X.loc[te])
    y_test = y.loc[te].to_numpy()

    ap, lo, hi, _ = boot_ap(y_test, probabilities)
    roc = roc_auc_score(y_test, probabilities)
    holdout_sha = hashlib.sha256(
        pd.util.hash_pandas_object(
            leads.loc[te, ["mql_id", "closed"]], index=False
        ).values.tobytes()
    ).hexdigest()

    model_dir = PROJECT_ROOT / "models"
    artifact_dir = PROJECT_ROOT / "artifacts"
    model_dir.mkdir(exist_ok=True)
    artifact_dir.mkdir(exist_ok=True)
    joblib.dump(artifact, model_dir / "logistic_regression.joblib")
    scored = leads.loc[te, ["mql_id", "first_contact_date", "closed", "origin"]].copy()
    scored["probability_closed"] = probabilities
    scored.to_parquet(artifact_dir / "holdout_predictions.parquet", index=False)

    metrics = {
        "seed": SEED,
        "model": "logistic regression",
        "train_window": "2018-01-01 to 2018-03-31",
        "test_window": "2018-04-01 to 2018-05-31",
        "train_and_validation_leads": int(refit.sum()),
        "test_leads": int(te.sum()),
        "test_closed": int(y_test.sum()),
        "auprc": float(ap),
        "auprc_90pct_lower": float(lo),
        "auprc_90pct_upper": float(hi),
        "roc_auc": float(roc),
        "train_seconds": round(train_seconds, 4),
        "end_to_end_seconds": round(time.perf_counter() - start, 4),
        "holdout_sha256": holdout_sha,
    }
    (artifact_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))
    print("Saved models/logistic_regression.joblib and artifacts/metrics.json")
    print("Reference: test AUPRC 0.175; interval 0.154–0.204; holdout SHA prefix 1ce7c5a3c90e")


if __name__ == "__main__":
    main()
