import pandas as pd

WINDOW_START = pd.Timestamp("2018-01-01")
TRAIN_END = pd.Timestamp("2018-03-01")
VALID_END = pd.Timestamp("2018-04-01")
TEST_END = pd.Timestamp("2018-06-01")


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
