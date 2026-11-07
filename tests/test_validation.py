"""Tests for LendingClub data validation."""

import pandas as pd
import pytest

from credit_risk.validation import validate_chunk, validate_columns


def test_required_columns_present():
    validate_columns(["issue_d", "loan_status", "loan_amnt"])


def test_missing_required_column():
    with pytest.raises(ValueError, match="loan_amnt"):
        validate_columns(["issue_d", "loan_status"])


def test_valid_chunk():
    df = pd.DataFrame(
        {
            "issue_d": ["Dec-2015", "Jan-2016"],
            "loan_status": ["Fully Paid", "Charged Off"],
            "loan_amnt": [10000, 15000],
        }
    )

    result = validate_chunk(df)

    assert result["rows"] == 2
    assert result["missing_issue_dates"] == 0
    assert result["invalid_loan_amounts"] == 0
    assert result["unknown_loan_statuses"] == []


def test_invalid_data():
    df = pd.DataFrame(
        {
            "issue_d": ["invalid"],
            "loan_status": ["Unexpected Status"],
            "loan_amnt": [-100],
        }
    )

    result = validate_chunk(df)

    assert result["missing_issue_dates"] == 1
    assert result["invalid_loan_amounts"] == 1
    assert result["unknown_loan_statuses"] == ["Unexpected Status"]
