"""Tests for credit-risk feature eligibility."""

import pandas as pd
import pytest

from credit_risk.feature_policy import (
    BASELINE_FEATURES,
    select_baseline_features,
)


@pytest.fixture
def loan_record():
    return pd.DataFrame(
        {
            "loan_amnt": [10000],
            "annual_inc": [60000],
            "dti": [15.5],
            "fico_range_low": [690],
            "fico_range_high": [694],
            "loan_status": ["Charged Off"],
            "target": [1],
            "last_pymnt_amnt": [500],
            "recoveries": [100],
            "grade": ["B"],
            "int_rate": [12.5],
        }
    )


def test_only_approved_features_returned(loan_record):
    features = select_baseline_features(loan_record)

    assert features.columns.tolist() == list(BASELINE_FEATURES)
    assert features.shape == (1, 5)


def test_outcome_fields_excluded(loan_record):
    features = select_baseline_features(loan_record)

    assert "target" not in features.columns
    assert "last_pymnt_amnt" not in features.columns
    assert "recoveries" not in features.columns


def test_missing_feature_raises_error(loan_record):
    data = loan_record.drop(columns=["annual_inc"])

    with pytest.raises(ValueError, match="annual_inc"):
        select_baseline_features(data)


def test_non_numeric_feature_raises_error(loan_record):
    data = loan_record.copy()
    data["annual_inc"] = "not available"

    with pytest.raises(ValueError):
        select_baseline_features(data)
