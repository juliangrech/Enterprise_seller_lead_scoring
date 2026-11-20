from .train import load_funnel
from .splits import split_masks
from .config import CLOSE_HORIZON_DAYS


def main():
    leads = load_funnel()

    days = (
        leads["won_date"] - leads["first_contact_date"]
    ).dt.days

    leads["closed"] = (
        days <= CLOSE_HORIZON_DAYS
    ).astype(int)

    test = leads.loc[split_masks(leads)["test"]].copy()

    groups = test.groupby([
        "first_contact_date",
        "landing_page_id",
        "origin"
    ], dropna=False).agg(
        leads=("mql_id", "size"),
        closed=("closed", "sum")
    )

    repeated = groups[groups["leads"] > 1]

    mixed = repeated[
        (repeated["closed"] > 0)
        & (repeated["closed"] < repeated["leads"])
    ]

    print("Total test leads:", len(test))
    print("Repeated input groups:", len(repeated))
    print("Leads in repeated groups:", repeated["leads"].sum())
    print("Groups with different outcomes:", len(mixed))
    print("Leads in mixed groups:", mixed["leads"].sum())


if __name__ == "__main__":
    main()
