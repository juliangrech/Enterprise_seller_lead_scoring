import pandas as pd
from .config import SPLITS

WINDOW_START = pd.Timestamp(SPLITS["window_start"])
TRAIN_END = pd.Timestamp(SPLITS["train_end"])
VALID_END = pd.Timestamp(SPLITS["validation_end"])
TEST_END = pd.Timestamp(SPLITS["test_end"])

def split_masks(leads: pd.DataFrame) -> dict:
    """Create the lecturer's forward-in-time data splits."""
    dates = pd.to_datetime(leads["first_contact_date"])

    if dates.isna().any():
        raise ValueError("Missing first-contact dates")

    return {
        "train": (dates >= WINDOW_START) & (dates < TRAIN_END),
        "validation": (dates >= TRAIN_END) & (dates < VALID_END),
        "test": (dates >= VALID_END) & (dates < TEST_END),
    }
