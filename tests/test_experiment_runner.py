"""Tests for chronological experiment model construction."""

from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from credit_risk.experiment_runner import make_model, run_experiments
from credit_risk.experiments import EXPERIMENTS


def test_all_experiment_models_are_unfitted_pipelines():
    for config in EXPERIMENTS:
        model = make_model(config)

        assert isinstance(model, Pipeline)
        assert "preprocessing" in model.named_steps
        assert "classifier" in model.named_steps
        assert not hasattr(model.named_steps["classifier"], "coef_")

        classifier = model.named_steps["classifier"]
        assert classifier.class_weight == config.class_weight
        assert classifier.random_state == config.random_state


def test_baseline_uses_standard_scaler():
    config = next(item for item in EXPERIMENTS if item.name == "baseline_unweighted")

    model = make_model(config)

    assert isinstance(
        model.named_steps["preprocessing"],
        StandardScaler,
    )


def test_expanded_uses_integrated_preprocessing():
    config = next(item for item in EXPERIMENTS if item.name == "expanded_unweighted")

    model = make_model(config)
    preprocessing = model.named_steps["preprocessing"]

    assert isinstance(preprocessing, Pipeline)
    assert "categorical_conversion" in preprocessing.named_steps
    assert "preprocessing" in preprocessing.named_steps


def test_validation_results_ignore_test_partition(tmp_path):
    """Test records must not influence training or validation metrics."""
    rng = np.random.default_rng(42)
    n = 40

    data = pd.DataFrame(
        {
            "id": [str(i) for i in range(n)],
            "split": (["train"] * 20 + ["validation"] * 10 + ["test"] * 10),
            "target": [0, 1] * 20,
            "loan_amnt": rng.uniform(5000, 25000, n),
            "annual_inc": rng.uniform(30000, 120000, n),
            "dti": rng.uniform(5, 30, n),
            "fico_range_low": rng.choice([660, 690, 720], n),
            "fico_range_high": rng.choice([664, 694, 724], n),
            "issue_d": (["Jan-2012"] * 20 + ["Jan-2013"] * 10 + ["Jan-2014"] * 10),
            "earliest_cr_line": ["Jan-2005"] * n,
            "revol_util": rng.uniform(10, 90, n),
            "revol_bal": rng.uniform(1000, 15000, n),
            "open_acc": rng.integers(2, 15, n),
            "total_acc": rng.integers(5, 30, n),
            "delinq_2yrs": rng.integers(0, 3, n),
            "inq_last_6mths": rng.integers(0, 4, n),
            "pub_rec": rng.integers(0, 2, n),
            "emp_length": ["5 years"] * n,
            "home_ownership": ["RENT", "OWN"] * 20,
            "purpose": ["debt_consolidation"] * n,
        }
    )

    original_path = tmp_path / "original.csv.gz"
    changed_path = tmp_path / "changed.csv.gz"

    data.to_csv(original_path, index=False, compression="gzip")

    modified = data.copy()
    test_mask = modified["split"] == "test"

    # Change only held-out test records.
    modified.loc[test_mask, "loan_amnt"] = 999999
    modified.loc[test_mask, "annual_inc"] = 1
    modified.loc[test_mask, "target"] = 1

    modified.to_csv(
        changed_path,
        index=False,
        compression="gzip",
    )

    # Run only one configuration to keep this test fast.
    baseline_config = [
        config for config in EXPERIMENTS if config.name == "baseline_unweighted"
    ]

    assert len(baseline_config) == 1

    with patch(
        "credit_risk.experiment_runner.EXPERIMENTS",
        baseline_config,
    ):
        original_results = run_experiments(original_path)
        modified_results = run_experiments(changed_path)

    # Changing test data must not alter validation results.
    pd.testing.assert_frame_equal(
        original_results,
        modified_results,
    )

    assert len(original_results) == 1
    assert original_results["experiment"].iloc[0] == ("baseline_unweighted")
