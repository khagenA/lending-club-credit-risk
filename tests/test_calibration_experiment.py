"""Tests for chronological calibration partitioning."""

from unittest.mock import patch

import pandas as pd
import pytest

from credit_risk.calibration_experiment import main, split_calibration_data


def make_sample_data():
    return pd.DataFrame(
        {
            "id": ["1", "2", "3", "4", "5", "6", "7", "8"],
            "split": [
                "train",
                "train",
                "train",
                "train",
                "validation",
                "validation",
                "test",
                "test",
            ],
            "issue_d": [
                "Jan-2012",
                "Feb-2012",
                "Sep-2012",
                "Oct-2012",
                "Jan-2013",
                "Feb-2013",
                "Jan-2014",
                "Feb-2014",
            ],
            "target": [0, 1, 0, 1, 0, 1, 0, 1],
        }
    )


def test_calibration_split_is_chronological():
    model, calibration, validation = split_calibration_data(make_sample_data())

    assert set(model["id"]) == {"1", "2"}
    assert set(calibration["id"]) == {"3", "4"}
    assert set(validation["id"]) == {"5", "6"}


def test_calibration_split_excludes_test_records():
    model, calibration, validation = split_calibration_data(make_sample_data())

    selected_ids = set(model["id"]) | set(calibration["id"]) | set(validation["id"])

    assert "7" not in selected_ids
    assert "8" not in selected_ids


def test_calibration_split_rejects_single_class():
    data = make_sample_data()
    data.loc[data["id"] == "4", "target"] = 0

    with pytest.raises(ValueError, match="both target classes"):
        split_calibration_data(data)


def test_main_uses_data_driven_partition_counts():
    """Report counts must come from the chronological data split."""
    data = make_sample_data()

    fake_results = pd.DataFrame(
        {
            "method": ["uncalibrated", "sigmoid", "isotonic"],
            "roc_auc": [0.64, 0.64, 0.63],
            "brier_score": [0.106, 0.105, 0.106],
        }
    )

    with (
        patch(
            "credit_risk.calibration_experiment._compare_calibration_methods",
            return_value=fake_results,
        ),
        patch(
            "credit_risk.calibration_experiment.pd.read_csv",
            return_value=data,
        ),
        patch(
            "credit_risk.calibration_experiment.build_calibration_report",
            return_value={"report_type": "test"},
        ) as build_report,
        patch(
            "credit_risk.calibration_experiment.save_validation_report"
        ) as save_report,
    ):
        main([])

    build_report.assert_called_once()

    kwargs = build_report.call_args.kwargs

    assert kwargs["model_count"] == 2
    assert kwargs["calibration_count"] == 2
    assert kwargs["validation_count"] == 2

    assert kwargs["results"] is fake_results

    save_report.assert_called_once()
    assert save_report.call_args.args[0] == {"report_type": "test"}


@pytest.mark.parametrize("issue_month", ["Sep-2011", "Sep-2014", None])
def test_calibration_rejects_mislabeled_or_missing_training_dates(issue_month):
    data = make_sample_data()
    data.loc[2, "issue_d"] = issue_month

    with pytest.raises(ValueError, match="Issue year and split must match"):
        split_calibration_data(data)
