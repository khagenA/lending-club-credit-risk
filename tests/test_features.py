"""Tests for credit-history feature engineering."""

import pandas as pd
import pytest

from credit_risk.features import (
    EXPANDED_FEATURES,
    calculate_credit_history_months,
    select_engineered_baseline_features,
    select_expanded_features,
)


def test_credit_history_calculation():
    issue = pd.Series(["Jan-2014", "Dec-2013"])
    credit = pd.Series(["Jan-2005", "Jun-2010"])

    result = calculate_credit_history_months(issue, credit)

    assert result.tolist() == [108, 42]


def test_future_credit_line_rejected():
    issue = pd.Series(["Jan-2014"])
    credit = pd.Series(["Feb-2014"])

    with pytest.raises(ValueError, match="cannot follow"):
        calculate_credit_history_months(issue, credit)


def test_invalid_credit_date_rejected():
    issue = pd.Series(["Jan-2014"])
    credit = pd.Series(["not-a-date"])

    with pytest.raises(ValueError, match="invalid"):
        calculate_credit_history_months(issue, credit)


def test_engineered_features_exclude_leakage():
    data = pd.DataFrame(
        {
            "loan_amnt": [10000],
            "annual_inc": [60000],
            "dti": [15.5],
            "fico_range_low": [690],
            "fico_range_high": [694],
            "issue_d": ["Jan-2014"],
            "earliest_cr_line": ["Jan-2005"],
            "target": [1],
            "loan_status": ["Charged Off"],
            "last_pymnt_amnt": [500],
            "recoveries": [100],
        }
    )

    result = select_engineered_baseline_features(data)

    assert result.shape == (1, 6)
    assert result["credit_history_months"].iloc[0] == 108
    assert "target" not in result.columns
    assert "last_pymnt_amnt" not in result.columns
    assert "recoveries" not in result.columns


def test_expanded_feature_selection():
    data = pd.DataFrame(
        {
            "loan_amnt": [10000],
            "annual_inc": [60000],
            "dti": [15.0],
            "fico_range_low": [690],
            "fico_range_high": [694],
            "issue_d": ["Jan-2014"],
            "earliest_cr_line": ["Jan-2005"],
            "revol_util": [45.5],
            "revol_bal": [5000],
            "open_acc": [7],
            "total_acc": [15],
            "delinq_2yrs": [0],
            "inq_last_6mths": [1],
            "pub_rec": [0],
            "emp_length": ["5 years"],
            "home_ownership": ["RENT"],
            "purpose": ["debt_consolidation"],
            "loan_status": ["Charged Off"],
            "target": [1],
            "recoveries": [1000],
        }
    )

    result = select_expanded_features(data)

    assert result.columns.tolist() == list(EXPANDED_FEATURES)
    assert result.shape == (1, 16)
    assert result["credit_history_months"].iloc[0] == 108

    # Outcome and post-origination fields must not be predictors.
    assert "target" not in result.columns
    assert "loan_status" not in result.columns
    assert "recoveries" not in result.columns


def test_expanded_features_allow_missing_values():
    data = pd.DataFrame(
        {
            "loan_amnt": [10000],
            "annual_inc": [60000],
            "dti": [15.0],
            "fico_range_low": [690],
            "fico_range_high": [694],
            "issue_d": ["Jan-2014"],
            "earliest_cr_line": ["Jan-2005"],
            "revol_util": [None],
            "revol_bal": [5000],
            "open_acc": [7],
            "total_acc": [15],
            "delinq_2yrs": [0],
            "inq_last_6mths": [1],
            "pub_rec": [0],
            "emp_length": [None],
            "home_ownership": ["RENT"],
            "purpose": ["debt_consolidation"],
        }
    )

    result = select_expanded_features(data)

    assert result.shape == (1, 16)
    assert pd.isna(result["revol_util"].iloc[0])
    assert pd.isna(result["emp_length"].iloc[0])


def test_expanded_features_reject_invalid_numeric_values():
    data = pd.DataFrame(
        {
            "loan_amnt": [10000],
            "annual_inc": [60000],
            "dti": [15.0],
            "fico_range_low": [690],
            "fico_range_high": [694],
            "issue_d": ["Jan-2014"],
            "earliest_cr_line": ["Jan-2005"],
            "revol_util": ["invalid"],
            "revol_bal": [5000],
            "open_acc": [7],
            "total_acc": [15],
            "delinq_2yrs": [0],
            "inq_last_6mths": [1],
            "pub_rec": [0],
            "emp_length": ["5 years"],
            "home_ownership": ["RENT"],
            "purpose": ["debt_consolidation"],
        }
    )

    with pytest.raises((ValueError, TypeError)):
        select_expanded_features(data)


def test_expanded_features_preserve_genuine_missing_numeric_values():
    data = pd.DataFrame(
        {
            "loan_amnt": [10000],
            "annual_inc": [60000],
            "dti": [15.0],
            "fico_range_low": [690],
            "fico_range_high": [694],
            "issue_d": ["Jan-2014"],
            "earliest_cr_line": ["Jan-2005"],
            "revol_util": [None],
            "revol_bal": [5000],
            "open_acc": [7],
            "total_acc": [15],
            "delinq_2yrs": [0],
            "inq_last_6mths": [1],
            "pub_rec": [0],
            "emp_length": ["5 years"],
            "home_ownership": ["RENT"],
            "purpose": ["debt_consolidation"],
        }
    )

    result = select_expanded_features(data)

    assert pd.isna(result["revol_util"].iloc[0])
    assert result.shape == (1, 16)
