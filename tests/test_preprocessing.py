"""Tests for the expanded credit-risk preprocessing pipeline."""

import numpy as np
import pandas as pd

from credit_risk.features import EXPANDED_FEATURES
from credit_risk.preprocessing import (
    make_expanded_preprocessor,
    prepare_categorical_missing_values,
)


def make_sample_features():
    """Return a small synthetic expanded feature dataset."""
    return pd.DataFrame(
        {
            "loan_amnt": [10000, 15000, 20000],
            "annual_inc": [50000, 70000, 90000],
            "dti": [12.0, 18.0, 24.0],
            "fico_range_low": [680, 700, 720],
            "fico_range_high": [684, 704, 724],
            "credit_history_months": [100, 150, 200],
            "revol_util": [20.0, np.nan, 65.0],
            "revol_bal": [2000, 4000, 6000],
            "open_acc": [5, 7, 9],
            "total_acc": [10, 15, 20],
            "delinq_2yrs": [0, 1, 0],
            "inq_last_6mths": [0, 1, 2],
            "pub_rec": [0, 0, 1],
            "emp_length": pd.Series(
                ["2 years", pd.NA, "10+ years"],
                dtype="string",
            ),
            "home_ownership": ["RENT", "MORTGAGE", "OWN"],
            "purpose": [
                "debt_consolidation",
                "credit_card",
                "home_improvement",
            ],
        }
    )[list(EXPANDED_FEATURES)]


def test_expanded_preprocessing_handles_missing_values():
    X = prepare_categorical_missing_values(make_sample_features())

    preprocessor = make_expanded_preprocessor()
    transformed = preprocessor.fit_transform(X)

    assert transformed.shape[0] == 3
    assert np.isfinite(
        transformed.toarray() if hasattr(transformed, "toarray") else transformed
    ).all()


def test_expanded_preprocessing_handles_unseen_categories():
    X_train = prepare_categorical_missing_values(make_sample_features())

    X_test = X_train.iloc[[0]].copy()
    X_test["home_ownership"] = "UNSEEN_CATEGORY"

    preprocessor = make_expanded_preprocessor()
    preprocessor.fit(X_train)

    transformed = preprocessor.transform(X_test)

    assert transformed.shape[0] == 1
    assert transformed.shape[1] == preprocessor.transform(X_train).shape[1]


def test_expanded_preprocessing_does_not_mutate_input():
    X = make_sample_features()
    original = X.copy(deep=True)

    prepare_categorical_missing_values(X)

    pd.testing.assert_frame_equal(X, original)
