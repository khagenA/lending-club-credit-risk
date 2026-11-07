"""Feature engineering for historical LendingClub credit-risk models."""

import pandas as pd

EXPANDED_NUMERIC_FEATURES = (
    "loan_amnt",
    "annual_inc",
    "dti",
    "fico_range_low",
    "fico_range_high",
    "credit_history_months",
    "revol_util",
    "revol_bal",
    "open_acc",
    "total_acc",
    "delinq_2yrs",
    "inq_last_6mths",
    "pub_rec",
)

EXPANDED_CATEGORICAL_FEATURES = (
    "emp_length",
    "home_ownership",
    "purpose",
)

EXPANDED_FEATURES = EXPANDED_NUMERIC_FEATURES + EXPANDED_CATEGORICAL_FEATURES


from credit_risk.feature_policy import (
    BASELINE_FEATURES,
    select_baseline_features,
)


def calculate_credit_history_months(
    issue_dates: pd.Series,
    credit_line_dates: pd.Series,
) -> pd.Series:
    """Calculate credit history length at loan funding, in months.

    Both dates are expected in the format 'Mon-YYYY'.
    Invalid, missing, or future credit-line dates raise an error.
    """
    if not issue_dates.index.equals(credit_line_dates.index):
        raise ValueError("Date series must have matching indexes")

    issue = pd.to_datetime(
        issue_dates,
        format="%b-%Y",
        errors="coerce",
    )

    credit = pd.to_datetime(
        credit_line_dates,
        format="%b-%Y",
        errors="coerce",
    )

    if issue.isna().any() or credit.isna().any():
        raise ValueError("Missing or invalid credit-history dates")

    months = (issue.dt.year - credit.dt.year) * 12 + issue.dt.month - credit.dt.month

    if (months < 0).any():
        raise ValueError("Credit-line date cannot follow loan issue date")

    return months.rename("credit_history_months").astype("int64")


def select_engineered_baseline_features(
    data: pd.DataFrame,
) -> pd.DataFrame:
    """Return baseline predictors with credit-history length added."""
    required_dates = {"issue_d", "earliest_cr_line"}
    missing = required_dates - set(data.columns)

    if missing:
        raise ValueError(f"Missing credit-history columns: {sorted(missing)}")

    features = select_baseline_features(data)

    features["credit_history_months"] = calculate_credit_history_months(
        data["issue_d"],
        data["earliest_cr_line"],
    )

    return features[list(BASELINE_FEATURES) + ["credit_history_months"]]


def select_expanded_features(data: pd.DataFrame) -> pd.DataFrame:
    """Build the approved expanded origination-time feature set."""
    required = (
        set(EXPANDED_NUMERIC_FEATURES)
        | set(EXPANDED_CATEGORICAL_FEATURES)
        | {"issue_d", "earliest_cr_line"}
    ) - {"credit_history_months"}

    missing = required - set(data.columns)

    if missing:
        raise ValueError(f"Missing expanded features: {sorted(missing)}")

    features = select_engineered_baseline_features(data)

    additional_numeric = set(EXPANDED_NUMERIC_FEATURES) - set(features.columns)

    for column in sorted(additional_numeric):
        features[column] = pd.to_numeric(
            data[column],
            errors="coerce",
        )

    for column in EXPANDED_CATEGORICAL_FEATURES:
        features[column] = data[column].astype("string")

    return features.loc[:, list(EXPANDED_FEATURES)]
