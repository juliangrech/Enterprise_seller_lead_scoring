import pandas as pd
import pytest

from lead_scoring.features import (
    asof_events,
    page_history,
    FEATURE_COLUMNS,
)


@pytest.fixture
def sample_leads():
    return pd.DataFrame({
        "first_contact_date": pd.to_datetime([
            "2018-01-01",
            "2018-01-02",
            "2018-01-02",
            "2018-01-03",
        ]),
        "landing_page_id": ["page-A"] * 4,
        "origin": ["social"] * 4,
        "won_date": pd.to_datetime([
            "2018-01-02", None, None, "2018-01-10"
        ]),
        "lead_type": ["post-call"] * 4,
        "declared_monthly_revenue": [100] * 4,
    })


def test_post_call_fields_are_inaccessible(sample_leads):
    events = asof_events(sample_leads)

    assert "lead_type" not in events
    assert "declared_monthly_revenue" not in events

    result = page_history(events, 0.1)
    assert list(result.columns) == FEATURE_COLUMNS

    with pytest.raises(ValueError):
        page_history(sample_leads, 0.1)


def test_same_day_and_future_events_are_excluded(sample_leads):
    events = asof_events(sample_leads)
    result = page_history(events, base_rate=0.1)

    assert result.loc[1, "page_leads_90d"] == 1
    assert result.loc[2, "page_leads_90d"] == 1

    assert result.loc[1, "page_wins_90d"] == 0
    assert result.loc[2, "page_wins_90d"] == 0

    assert result.loc[3, "page_leads_90d"] == 3
    assert result.loc[3, "page_wins_90d"] == 1
