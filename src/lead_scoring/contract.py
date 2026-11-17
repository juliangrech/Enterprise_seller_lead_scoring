import pandas as pd


def validate_raw_inputs(mql, deals):
    required = {
        "marketing leads": (
            mql,
            {"mql_id", "first_contact_date",
             "landing_page_id", "origin"},
        ),
        "closed deals": (
            deals,
            {"mql_id", "seller_id", "won_date"},
        ),
    }

    for name, (df, columns) in required.items():
        missing = columns - set(df.columns)
        if missing:
            raise ValueError(f"{name}: missing columns {missing}")

        if df.empty:
            raise ValueError(f"{name}: dataset is empty")

        if df["mql_id"].isna().any():
            raise ValueError(f"{name}: missing lead IDs")

        if df["mql_id"].duplicated().any():
            raise ValueError(f"{name}: duplicate lead IDs")

    contact = pd.to_datetime(
        mql["first_contact_date"], errors="coerce"
    )
    won = pd.to_datetime(
        deals["won_date"], errors="coerce"
    )

    if contact.isna().any() or won.isna().any():
        raise ValueError("Invalid or missing dates")

    if not contact.between(
        "2017-01-01", "2018-12-31"
    ).all():
        raise ValueError("Contact dates outside expected range")

    return {
        "marketing_leads": len(mql),
        "closed_deals": len(deals),
    }


if __name__ == "__main__":
    from .train import get_raw

    mql = pd.read_csv(
        get_raw("olist_marketing_qualified_leads_dataset.csv")
    )
    deals = pd.read_csv(
        get_raw("olist_closed_deals_dataset.csv"),
        usecols=lambda c: c not in ("sdr_id", "sr_id"),
    )

    print(validate_raw_inputs(mql, deals))
