import pandas as pd
import pytest

from lead_scoring.evaluate import fingerprint, verify_holdout
from lead_scoring.config import CONFIG


def test_holdout_hash_detects_changed_outcome(monkeypatch):
    leads = pd.DataFrame({
        "mql_id": ["a", "b"],
        "first_contact_date": pd.to_datetime(["2018-04-01", "2018-04-02"]),
        "landing_page_id": ["x", "y"],
        "origin": ["search", "social"],
        "won_date": pd.to_datetime([None, "2018-04-09"]),
        "closed": [0, 1],
    })
    masks = {"test": pd.Series([True, True])}
    expected = fingerprint(leads)
    monkeypatch.setitem(CONFIG, "gate", {
        "holdout_start": "2018-04-01", "holdout_sha256": expected,
    })
    assert verify_holdout(leads, masks) == expected
    assert fingerprint(leads.iloc[::-1]) == expected
    leads.loc[0, "closed"] = 1
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        verify_holdout(leads, masks)
