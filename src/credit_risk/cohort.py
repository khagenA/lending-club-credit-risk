"""Cohort selection for historical LendingClub loan analysis."""

import pandas as pd

TARGET_LABELS = {
    "Fully Paid": 0,
    "Charged Off": 1,
}

COHORT_YEARS = (2012, 2013, 2014)
LOAN_TERM_MONTHS = 36


def select_modeling_cohort(df: pd.DataFrame) -> pd.DataFrame:
    """Select 36-month resolved loans issued from 2012 to 2014.

    This function does not establish feature eligibility or
    the observation cutoff; those are validated separately.
    """
    required = {"issue_d", "term", "loan_status"}
    missing = required - set(df.columns)

    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    data = df.copy()

    issue_dates = pd.to_datetime(
        data["issue_d"],
        format="%b-%Y",
        errors="coerce",
    )

    terms = pd.to_numeric(
        data["term"].astype("string").str.extract(r"(\d+)", expand=False),
        errors="coerce",
    )

    mask = (
        issue_dates.dt.year.isin(COHORT_YEARS)
        & terms.eq(LOAN_TERM_MONTHS)
        & data["loan_status"].isin(TARGET_LABELS)
    )

    selected = data.loc[mask].copy()

    selected["issue_date"] = issue_dates.loc[mask]
    selected["target"] = selected["loan_status"].map(TARGET_LABELS).astype(int)

    return selected.reset_index(drop=True)


def assign_temporal_split(df: pd.DataFrame) -> pd.DataFrame:
    """Assign preselected loans to chronological data partitions."""
    data = df.copy()

    if "issue_date" not in data.columns:
        raise ValueError("Missing issue_date column")

    years = pd.to_datetime(data["issue_date"]).dt.year

    if not years.isin(COHORT_YEARS).all():
        raise ValueError("Data contains years outside the modeling cohort")

    split_map = {
        2012: "train",
        2013: "validation",
        2014: "test",
    }

    data["split"] = years.map(split_map)

    return data
