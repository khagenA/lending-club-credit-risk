"""Cohort selection for historical LendingClub loan analysis."""

import pandas as pd

TARGET_LABELS = {
    "Fully Paid": 0,
    "Charged Off": 1,
}

SPLIT_BY_YEAR = {2012: "train", 2013: "validation", 2014: "test"}
COHORT_YEARS = tuple(SPLIT_BY_YEAR)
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

    data["split"] = years.map(SPLIT_BY_YEAR)

    return data


def split_development_data(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Validate cohort metadata and return only 2012 training and 2013 validation."""
    missing = {"issue_d", "split", "target"} - set(data.columns)
    if missing:
        raise ValueError(f"Missing cohort columns: {sorted(missing)}")

    years = pd.to_datetime(data["issue_d"], format="%b-%Y", errors="coerce").dt.year
    expected_splits = years.map(SPLIT_BY_YEAR)
    if (
        not (expected_splits.notna() & expected_splits.eq(data["split"]))
        .fillna(False)
        .all()
    ):
        raise ValueError(
            "Issue year and split must match: 2012 train, 2013 validation, 2014 test"
        )

    development = data.loc[data["split"].isin(["train", "validation"])]
    if "id" in development:
        ids = development["id"].astype("string").str.strip()
        if ids.isna().any() or ids.eq("").any() or ids.duplicated().any():
            raise ValueError("Development loan IDs must be present and unique")

    train = development.loc[development["split"] == "train"].copy()
    validation = development.loc[development["split"] == "validation"].copy()
    if train.empty or validation.empty:
        raise ValueError("Training or validation partition is empty")

    for name, partition in (("Training", train), ("Validation", validation)):
        target = pd.to_numeric(partition["target"], errors="coerce")
        if not target.isin([0, 1]).all() or target.nunique() != 2:
            raise ValueError(
                f"{name} target must contain both target classes (0 and 1) only"
            )
        partition["target"] = target.astype(int)

    return train, validation
