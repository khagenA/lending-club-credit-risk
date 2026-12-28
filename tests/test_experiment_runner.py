"""Tests for chronological experiment model construction."""

from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from credit_risk.experiment_runner import (
    evaluate_final_candidate,
    main,
    make_model,
    run_experiments,
)
from credit_risk.experiments import EXPERIMENTS
from credit_risk.features import EXPANDED_FEATURES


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


def test_frozen_final_candidate_configuration():
    config = next(item for item in EXPERIMENTS if item.name == "expanded_unweighted")
    model = make_model(config)
    classifier = model.named_steps["classifier"]

    assert config.feature_set == "expanded"
    assert config.class_weight is None
    assert config.random_state == 42
    assert list(EXPANDED_FEATURES) == [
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
        "emp_length",
        "home_ownership",
        "purpose",
    ]
    assert classifier.max_iter == 2000
    assert classifier.class_weight is None
    assert classifier.random_state == 42
    assert classifier.solver == "lbfgs"

    columns = model.named_steps["preprocessing"].named_steps["preprocessing"]
    transformers = {name: transformer for name, transformer, _ in columns.transformers}
    numeric_steps = dict(transformers["numeric"].steps)
    categorical_steps = dict(transformers["categorical"].steps)
    assert numeric_steps["imputer"].strategy == "median"
    assert isinstance(numeric_steps["scaler"], StandardScaler)
    assert categorical_steps["imputer"].strategy == "constant"
    assert categorical_steps["imputer"].fill_value == "Missing"
    assert isinstance(categorical_steps["encoder"], OneHotEncoder)
    assert categorical_steps["encoder"].handle_unknown == "ignore"


def test_final_evaluation_fits_train_only_and_scores_test_only(monkeypatch):
    rng = np.random.default_rng(19)
    rows_per_partition = 12
    splits = ["train"] * rows_per_partition
    splits += ["validation"] * rows_per_partition
    splits += ["test"] * rows_per_partition
    partition_ids = np.repeat([2012, 2013, 2014], rows_per_partition)
    targets = np.tile([0, 1], 18)
    data = pd.DataFrame(
        {
            "split": splits,
            "target": targets,
            "loan_amnt": partition_ids * 100 + np.arange(len(splits)),
            "annual_inc": rng.uniform(30000, 120000, len(splits)),
            "dti": rng.uniform(5, 30, len(splits)),
            "fico_range_low": rng.choice([660, 690, 720], len(splits)),
            "fico_range_high": rng.choice([664, 694, 724], len(splits)),
            "issue_d": ["Jan-2012"] * 12 + ["Jan-2013"] * 12 + ["Jan-2014"] * 12,
            "earliest_cr_line": ["Jan-2005"] * len(splits),
            "revol_util": rng.uniform(10, 90, len(splits)),
            "revol_bal": rng.uniform(1000, 15000, len(splits)),
            "open_acc": rng.integers(2, 15, len(splits)),
            "total_acc": rng.integers(5, 30, len(splits)),
            "delinq_2yrs": rng.integers(0, 3, len(splits)),
            "inq_last_6mths": rng.integers(0, 4, len(splits)),
            "pub_rec": rng.integers(0, 2, len(splits)),
            "emp_length": ["5 years"] * len(splits),
            "home_ownership": ["RENT", "OWN"] * 18,
            "purpose": ["debt_consolidation"] * len(splits),
        }
    )
    seen = {"fit_features": None, "fit_targets": None, "score_features": None}

    class RecordingModel:
        def fit(self, X, y):
            seen["fit_features"] = X["loan_amnt"].tolist()
            seen["fit_targets"] = y.tolist()
            return self

        def predict_proba(self, X):
            seen["score_features"] = X["loan_amnt"].tolist()
            positive = np.tile([0.1, 0.9], len(X) // 2)
            return np.column_stack([1 - positive, positive])

    monkeypatch.setattr(
        "credit_risk.experiment_runner.make_model", lambda config: RecordingModel()
    )
    results, _ = evaluate_final_candidate(data)

    expected_train = data.loc[data["split"] == "train", "loan_amnt"].tolist()
    expected_test = data.loc[data["split"] == "test", "loan_amnt"].tolist()
    assert seen["fit_features"] == expected_train
    assert seen["fit_targets"] == data.loc[data["split"] == "train", "target"].tolist()
    assert seen["score_features"] == expected_test
    assert not set(seen["fit_features"]) & set(
        data.loc[data["split"] == "validation", "loan_amnt"]
    )
    assert results.loc[0, "experiment"] == "expanded_unweighted"
    assert results.loc[0, "test_records"] == rows_per_partition


def test_final_evaluation_rejects_mislabeled_years():
    rng = np.random.default_rng(23)
    size = 12
    data = pd.DataFrame(
        {
            "split": ["train"] * 6 + ["test"] * 6,
            "target": [0, 1] * 6,
            "issue_d": ["Jan-2013"] * 6 + ["Jan-2014"] * 6,
            "earliest_cr_line": ["Jan-2005"] * size,
            "loan_amnt": rng.uniform(5000, 25000, size),
            "annual_inc": rng.uniform(30000, 120000, size),
            "dti": rng.uniform(5, 30, size),
            "fico_range_low": rng.choice([660, 690, 720], size),
            "fico_range_high": rng.choice([664, 694, 724], size),
            "revol_util": rng.uniform(10, 90, size),
            "revol_bal": rng.uniform(1000, 15000, size),
            "open_acc": rng.integers(2, 15, size),
            "total_acc": rng.integers(5, 30, size),
            "delinq_2yrs": rng.integers(0, 3, size),
            "inq_last_6mths": rng.integers(0, 4, size),
            "pub_rec": rng.integers(0, 2, size),
            "emp_length": ["5 years"] * size,
            "home_ownership": ["RENT", "OWN"] * 6,
            "purpose": ["debt_consolidation"] * size,
        }
    )

    with pytest.raises(ValueError, match="2012 training and 2014 test"):
        evaluate_final_candidate(data)


@pytest.fixture
def synthetic_cohort():
    rng = np.random.default_rng(42)
    n = 40

    return pd.DataFrame(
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


def test_validation_results_ignore_test_partition(tmp_path, synthetic_cohort):
    """Test records must not influence training or validation metrics."""
    data = synthetic_cohort
    original_path = tmp_path / "original.csv.gz"
    changed_path = tmp_path / "changed.csv.gz"

    data.to_csv(original_path, index=False, compression="gzip")

    modified = data.copy()
    test_mask = modified["split"] == "test"

    # Change only held-out test records.
    modified.loc[test_mask, "loan_amnt"] = 999999
    modified.loc[test_mask, "annual_inc"] = 1
    modified["target"] = modified["target"].astype("string")
    modified.loc[test_mask, "target"] = "invalid held-out target"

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


@pytest.mark.parametrize(
    ("row", "column", "value", "message"),
    [
        (0, "issue_d", "Jan-2014", "Issue year and split must match"),
        (20, "issue_d", "Jan-2012", "Issue year and split must match"),
        (20, "split", None, "Issue year and split must match"),
        (30, "split", "holdout", "Issue year and split must match"),
        (20, "id", "0", "loan IDs must be present and unique"),
        (0, "target", None, "Training target"),
        (20, "target", 0.5, "Validation target"),
        (20, "dti", None, "Baseline features must not contain missing values"),
    ],
)
def test_validation_rejects_invalid_cohort(
    tmp_path, synthetic_cohort, row, column, value, message
):
    synthetic_cohort[column] = synthetic_cohort[column].astype(object)
    synthetic_cohort.loc[row, column] = value
    path = tmp_path / "cohort.csv.gz"
    synthetic_cohort.to_csv(path, index=False)

    with pytest.raises(ValueError, match=message):
        run_experiments(path)


def test_validation_fits_expanded_preprocessing_on_training_only(
    tmp_path, synthetic_cohort, monkeypatch
):
    train = synthetic_cohort["split"] == "train"
    validation = synthetic_cohort["split"] == "validation"
    synthetic_cohort.loc[train, "annual_inc"] = 51_000
    synthetic_cohort.loc[validation, "annual_inc"] = 900_000
    synthetic_cohort.loc[[0, 20], "annual_inc"] = np.nan
    synthetic_cohort.loc[[0, 20], "emp_length"] = None
    synthetic_cohort.loc[validation, "purpose"] = "validation_only"
    path = tmp_path / "cohort.csv.gz"
    synthetic_cohort.to_csv(path, index=False)
    config = next(item for item in EXPERIMENTS if item.name == "expanded_unweighted")
    model = make_model(config)
    monkeypatch.setattr("credit_risk.experiment_runner.EXPERIMENTS", (config,))
    monkeypatch.setattr("credit_risk.experiment_runner.make_model", lambda _: model)

    run_experiments(path)

    preprocessing = model.named_steps["preprocessing"].named_steps["preprocessing"]
    numeric = preprocessing.named_transformers_["numeric"]
    categorical = preprocessing.named_transformers_["categorical"]
    assert numeric.named_steps["imputer"].statistics_[1] == 51_000
    assert numeric.named_steps["scaler"].mean_[1] == 51_000
    categories = categorical.named_steps["encoder"].categories_
    assert "Missing" in categories[0]
    assert "validation_only" not in categories[2]


def test_final_cli_rejects_execution_before_reading_data(capsys):
    with (
        patch("credit_risk.experiment_runner.pd.read_csv") as read_csv,
        pytest.raises(SystemExit) as error,
    ):
        main(["--final-test"])

    assert error.value.code == 2
    assert "2014 final evaluation is closed" in capsys.readouterr().err
    read_csv.assert_not_called()
