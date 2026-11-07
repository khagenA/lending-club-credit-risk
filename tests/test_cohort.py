"""Tests for loan cohort selection and temporal splitting."""

import pandas as pd

from credit_risk.cohort import (
    assign_temporal_split,
    select_modeling_cohort,
)


def test_cohort_selection():
    df = pd.DataFrame(
        {
            "issue_d": [
                "Jan-2012",
                "Jun-2013",
                "Dec-2014",
                "Jan-2015",
                "Feb-2014",
            ],
            "term": [
                "36 months",
                "36 months",
                "36 months",
                "36 months",
                "60 months",
            ],
            "loan_status": [
                "Fully Paid",
                "Charged Off",
                "Fully Paid",
                "Fully Paid",
                "Charged Off",
            ],
        }
    )

    result = select_modeling_cohort(df)

    assert len(result) == 3
    assert result["target"].tolist() == [0, 1, 0]


def test_temporal_split():
    df = pd.DataFrame(
        {
            "issue_d": [
                "Jan-2012",
                "Jan-2013",
                "Jan-2014",
            ],
            "term": ["36 months"] * 3,
            "loan_status": [
                "Fully Paid",
                "Charged Off",
                "Fully Paid",
            ],
        }
    )

    cohort = select_modeling_cohort(df)
    result = assign_temporal_split(cohort)

    assert result["split"].tolist() == [
        "train",
        "validation",
        "test",
    ]
