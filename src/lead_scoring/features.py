import numpy as np
import pandas as pd

from .config import PRIOR_LEADS

FEATURE_EVENT_COLUMNS = [
    "first_contact_date",
    "landing_page_id",
    "origin",
    "won_date",
]

FEATURE_COLUMNS = [
    "origin",
    "page_age_days",
    "page_leads_90d",
    "page_wins_90d",
    "page_win_rate_90d",
    "weekday",
]


def asof_events(leads: pd.DataFrame) -> pd.DataFrame:
    """Keep only the columns needed for as-of features."""
    return leads.loc[:, FEATURE_EVENT_COLUMNS].copy()


def page_history(L: pd.DataFrame, base_rate: float) -> pd.DataFrame:
    """Calculate landing-page history using past events only."""
    if set(L.columns) != set(FEATURE_EVENT_COLUMNS):
        raise ValueError(
            "page_history requires only the four allowed event columns"
        )

    if not L.first_contact_date.is_monotonic_increasing:
        raise ValueError("Input must be sorted by first_contact_date")

    X = pd.DataFrame(index=L.index)
    t = L.first_contact_date.values
    leads_90 = np.zeros(len(L))
    wins_90 = np.zeros(len(L))
    age = np.zeros(len(L))

    for page, idx in L.groupby("landing_page_id").indices.items():
        ts = t[idx]

        leads_90[idx] = (
            np.searchsorted(ts, ts, side="left")
            - np.searchsorted(
                ts, ts - np.timedelta64(90, "D"), side="left"
            )
        )

        age[idx] = (ts - ts.min()) / np.timedelta64(1, "D")

        w = np.sort(L.won_date.values[idx][~np.isnat(L.won_date.values[idx])])

        wins_90[idx] = (np.searchsorted(w, ts, side="left") - np.searchsorted(w, ts - np.timedelta64(90, "D"), side="left"))

    X["origin"] = L.origin.astype("category")
    X["page_age_days"] = age
    X["page_leads_90d"] = leads_90
    X["page_wins_90d"] = wins_90

    X["page_win_rate_90d"] = (wins_90 + PRIOR_LEADS * base_rate) / (leads_90 + PRIOR_LEADS)
    X["weekday"] = L.first_contact_date.dt.day_of_week

    return X
