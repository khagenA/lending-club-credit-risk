"""Schema and data-quality checks for LendingClub loan records."""

from collections.abc import Iterable

import pandas as pd

REQUIRED_COLUMNS = frozenset({"issue_d", "loan_status", "loan_amnt"})

KNOWN_LOAN_STATUSES = frozenset(
    {
        "Fully Paid",
        "Charged Off",
        "Current",
        "Late (16-30 days)",
        "Late (31-120 days)",
        "In Grace Period",
        "Default",
        "Does not meet the credit policy. Status:Fully Paid",
        "Does not meet the credit policy. Status:Charged Off",
        "Issued",
    }
)


def validate_columns(columns: Iterable[str]) -> None:
    """Require the minimum fields needed for initial data profiling."""
    missing = REQUIRED_COLUMNS.difference(columns)

    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")


def validate_chunk(df: pd.DataFrame) -> dict:
    """Return a data-quality summary without modifying the input."""
    validate_columns(df.columns)

    issue_dates = pd.to_datetime(
        df["issue_d"],
        format="%b-%Y",
        errors="coerce",
    )

    loan_amounts = pd.to_numeric(
        df["loan_amnt"],
        errors="coerce",
    )

    statuses = df["loan_status"].dropna().astype(str).str.strip()
    unknown_statuses = sorted(set(statuses.unique()) - KNOWN_LOAN_STATUSES)

    return {
        "rows": len(df),
        "missing_issue_dates": int(issue_dates.isna().sum()),
        "missing_loan_status": int(df["loan_status"].isna().sum()),
        "invalid_loan_amounts": int((loan_amounts.isna() | (loan_amounts <= 0)).sum()),
        "unknown_loan_statuses": unknown_statuses,
    }
