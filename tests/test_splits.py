
import pandas as pd

from lead_scoring.splits import split_masks


def test_forward_splits():
    leads = pd.DataFrame({
        "first_contact_date": pd.to_datetime([
            "2017-12-31",
            "2018-01-01",
            "2018-02-28",
            "2018-03-01",
            "2018-03-31",
            "2018-04-01",
            "2018-05-31",
            "2018-06-01",
        ])
    })

    masks = split_masks(leads)

    assert masks["train"].sum() == 2
    assert masks["validation"].sum() == 2
    assert masks["test"].sum() == 2

    # December 2017 must not enter training.
    assert not masks["train"].iloc[0]

    # June 2018 must not enter the frozen test.
    assert not masks["test"].iloc[-1]


def test_missing_dates_are_rejected():
    leads = pd.DataFrame({
        "first_contact_date": [pd.NaT]
    })

    try:
        split_masks(leads)
    except ValueError:
        return

    raise AssertionError("Missing dates were accepted")
