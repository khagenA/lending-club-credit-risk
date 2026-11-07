"""Integration tests for the expanded credit-risk model."""

import numpy as np
import pandas as pd

from credit_risk.features import EXPANDED_FEATURES
from credit_risk.model import make_expanded_model


def test_expanded_model_fit_and_predict():
    n = 30
    rng = np.random.default_rng(42)

    data = pd.DataFrame(
        {
            "loan_amnt": rng.uniform(5000, 25000, n),
            "annual_inc": rng.uniform(30000, 120000, n),
            "dti": rng.uniform(5, 30, n),
            "fico_range_low": rng.choice([660, 690, 720], n),
            "fico_range_high": rng.choice([664, 694, 724], n),
            "credit_history_months": rng.integers(36, 300, n),
            "revol_util": rng.uniform(10, 90, n),
            "revol_bal": rng.uniform(1000, 15000, n),
            "open_acc": rng.integers(2, 15, n),
            "total_acc": rng.integers(5, 30, n),
            "delinq_2yrs": rng.integers(0, 3, n),
            "inq_last_6mths": rng.integers(0, 4, n),
            "pub_rec": rng.integers(0, 2, n),
            "emp_length": pd.Series(
                ["2 years", "5 years", None] * 10,
                dtype="string",
            ),
            "home_ownership": ["RENT", "OWN", "MORTGAGE"] * 10,
            "purpose": [
                "debt_consolidation",
                "credit_card",
                "home_improvement",
            ]
            * 10,
        }
    )[list(EXPANDED_FEATURES)]

    y = np.array([0, 1] * 15)

    model = make_expanded_model()
    model.fit(data, y)

    probabilities = model.predict_proba(data)

    assert probabilities.shape == (n, 2)
    assert np.isfinite(probabilities).all()
    assert np.all((probabilities >= 0) & (probabilities <= 1))


def test_expanded_model_handles_unseen_categories():
    n = 20
    rng = np.random.default_rng(7)

    data = pd.DataFrame(
        {
            "loan_amnt": rng.uniform(5000, 20000, n),
            "annual_inc": rng.uniform(30000, 90000, n),
            "dti": rng.uniform(5, 30, n),
            "fico_range_low": [690] * n,
            "fico_range_high": [694] * n,
            "credit_history_months": rng.integers(36, 300, n),
            "revol_util": rng.uniform(10, 90, n),
            "revol_bal": rng.uniform(1000, 15000, n),
            "open_acc": rng.integers(2, 15, n),
            "total_acc": rng.integers(5, 30, n),
            "delinq_2yrs": [0] * n,
            "inq_last_6mths": [1] * n,
            "pub_rec": [0] * n,
            "emp_length": ["3 years"] * n,
            "home_ownership": ["RENT"] * n,
            "purpose": ["debt_consolidation"] * n,
        }
    )[list(EXPANDED_FEATURES)]

    model = make_expanded_model()
    model.fit(data, np.array([0, 1] * 10))

    unseen = data.iloc[[0]].copy()
    unseen["home_ownership"] = "UNSEEN_CATEGORY"
    unseen["emp_length"] = pd.NA

    probabilities = model.predict_proba(unseen)

    assert probabilities.shape == (1, 2)
    assert np.isfinite(probabilities).all()
