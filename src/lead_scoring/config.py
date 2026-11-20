from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]

with (ROOT / "config" / "config.yaml").open() as file:
    CONFIG = yaml.safe_load(file)

SEED = CONFIG["training"]["seed"]
N_BOOT = CONFIG["training"]["bootstrap_samples"]
CI = tuple(CONFIG["training"]["confidence_percentiles"])

LR_C = CONFIG["model"]["C"]
MAX_ITER = CONFIG["model"]["max_iter"]
PRIOR_LEADS = CONFIG["model"]["prior_leads"]

KAGGLE_HANDLE = CONFIG["data"]["kaggle_handle"]
CLOSE_HORIZON_DAYS = CONFIG["data"]["close_horizon_days"]

SPLITS = CONFIG["splits"]
