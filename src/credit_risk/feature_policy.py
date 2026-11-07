"""Feature eligibility policy for historical credit-risk modeling."""

import pandas as pd

BASELINE_FEATURES = (
    "loan_amnt",
    "annual_inc",
    "dti",
    "fico_range_low",
    "fico_range_high",
)

PROHIBITED_FEATURES = frozenset(
    {
        "loan_status",
        "target",
        "last_pymnt_d",
        "last_pymnt_amnt",
        "next_pymnt_d",
        "total_pymnt",
        "total_pymnt_inv",
        "total_rec_prncp",
        "total_rec_int",
        "recoveries",
        "collection_recovery_fee",
        "out_prncp",
        "out_prncp_inv",
        "last_credit_pull_d",
    }
)


def select_baseline_features(
    data: pd.DataFrame,
) -> pd.DataFrame:
    """Return only approved numerical baseline predictors.

    Additional columns are intentionally discarded.
    """
    missing = set(BASELINE_FEATURES) - set(data.columns)

    if missing:
        raise ValueError(f"Missing baseline features: {sorted(missing)}")

    selected = data.loc[:, list(BASELINE_FEATURES)].copy()

    for column in BASELINE_FEATURES:
        selected[column] = pd.to_numeric(
            selected[column],
            errors="raise",
        )

    return selected
