"""Tests for reproducible experiment reporting."""

import hashlib
import json

import pandas as pd
import pytest

from credit_risk.features import (
    EXPANDED_CATEGORICAL_FEATURES,
    EXPANDED_FEATURES,
    EXPANDED_NUMERIC_FEATURES,
)
from credit_risk.reporting import (
    build_calibration_report,
    build_final_evaluation_report,
    build_validation_report,
    calculate_sha256,
    get_environment_info,
    save_validation_report,
)


def test_build_validation_report(tmp_path):
    dataset = tmp_path / "sample.csv.gz"
    dataset.write_bytes(b"sample dataset")
    results = pd.DataFrame(
        [
            {
                "experiment": "baseline_unweighted",
                "roc_auc": 0.62,
                "average_precision": 0.18,
                "brier_score": 0.11,
                "overall_bias": 0.01,
                "mean_absolute_bin_gap": 0.02,
                "max_absolute_bin_gap": 0.03,
            },
            {
                "experiment": "expanded_unweighted",
                "roc_auc": 0.65,
                "average_precision": 0.19,
                "brier_score": 0.10,
                "overall_bias": 0.01,
                "mean_absolute_bin_gap": 0.02,
                "max_absolute_bin_gap": 0.03,
            },
        ]
    )

    report = build_validation_report(
        results=results,
        dataset_path=str(dataset),
        train_count=43470,
        validation_count=100422,
        validation_rate=0.1233,
    )

    assert report["report_type"] == "chronological_validation"
    assert report["training"]["year"] == 2012
    assert report["training"]["records"] == 43470
    assert report["validation"]["records"] == 100422
    assert report["test"]["evaluated"] is False
    assert len(report["experiments"]) == 2

    expanded = report["experiments"][1]
    assert expanded["feature_set"] == "expanded"
    assert expanded["class_weight"] is None
    assert expanded["metrics"]["roc_auc"] == 0.65
    assert report["dataset_sha256"] == calculate_sha256(dataset)
    assert report["validation"]["charged_off_rate"] == 0.1233
    assert report["environment"]["python"] == "3.13.12" or bool(
        report["environment"]["python"]
    )
    assert expanded["metrics"]["overall_bias"] == 0.01


def test_save_validation_report(tmp_path):
    report = {
        "report_type": "chronological_validation",
        "test": {"evaluated": False},
    }

    path = tmp_path / "reports" / "validation_results.json"

    save_validation_report(report, path)

    assert path.exists()

    loaded = json.loads(path.read_text(encoding="utf-8"))
    assert loaded == report


def test_report_rejects_invalid_numeric_values(tmp_path):
    report = {"roc_auc": float("nan")}
    path = tmp_path / "invalid_report.json"
    path.write_text("existing report", encoding="utf-8")

    with pytest.raises(ValueError):
        save_validation_report(report, path)

    assert path.read_text(encoding="utf-8") == "existing report"


@pytest.mark.parametrize(
    ("filename", "report_type"),
    [
        ("final_evaluation_results.json", "chronological_validation"),
        ("archived_results.json", "final_out_of_time_evaluation"),
    ],
)
def test_report_writer_preserves_frozen_file(tmp_path, filename, report_type):
    path = tmp_path / filename
    path.write_bytes(b"frozen report")

    with pytest.raises(FileExistsError):
        save_validation_report({"report_type": report_type}, path)

    assert path.read_bytes() == b"frozen report"


def test_calculate_sha256(tmp_path):
    """Checksum must match the SHA-256 of the exact file bytes."""
    dataset = tmp_path / "sample.csv.gz"

    content = b"sample dataset content for checksum testing"
    dataset.write_bytes(content)

    expected = hashlib.sha256(content).hexdigest()
    actual = calculate_sha256(dataset)

    assert actual == expected
    assert len(actual) == 64


def test_calculate_sha256_missing_file(tmp_path):
    """Missing dataset files must raise an explicit error."""
    missing_path = tmp_path / "missing.csv.gz"

    with pytest.raises(FileNotFoundError):
        calculate_sha256(missing_path)


def test_get_environment_info():
    """Environment metadata must contain installed versions."""
    info = get_environment_info()

    assert set(info) == {
        "python",
        "numpy",
        "pandas",
        "scikit_learn",
    }

    assert all(isinstance(version, str) and version for version in info.values())


def test_build_calibration_report(tmp_path):
    dataset = tmp_path / "sample.csv.gz"
    dataset.write_bytes(b"sample calibration dataset")

    results = pd.DataFrame(
        {
            "method": ["uncalibrated", "sigmoid", "isotonic"],
            "roc_auc": [0.64, 0.64, 0.63],
            "average_precision": [0.19, 0.19, 0.18],
            "brier_score": [0.106, 0.105, 0.106],
            "overall_bias": [0.03, 0.01, 0.01],
            "mean_absolute_bin_gap": [0.03, 0.01, 0.02],
            "max_absolute_bin_gap": [0.06, 0.02, 0.04],
        }
    )

    report = build_calibration_report(
        results=results,
        dataset_path=dataset,
        model_count=23209,
        calibration_count=20261,
        validation_count=100422,
    )

    assert report["report_type"] == "chronological_calibration"
    assert report["dataset_sha256"] == calculate_sha256(dataset)
    assert report["model_fitting"]["records"] == 23209
    assert report["calibration"]["records"] == 20261
    assert report["validation"]["records"] == 100422
    assert report["test"]["evaluated"] is False
    assert len(report["experiments"]) == 3


def test_calibration_report_requires_all_methods(tmp_path):
    dataset = tmp_path / "sample.csv.gz"
    dataset.write_bytes(b"sample")

    results = pd.DataFrame({"method": ["uncalibrated", "sigmoid"]})

    with pytest.raises(ValueError, match="all three methods"):
        build_calibration_report(
            results=results,
            dataset_path=dataset,
            model_count=23209,
            calibration_count=20261,
            validation_count=100422,
        )


def test_build_final_evaluation_report_requires_frozen_candidate(tmp_path):
    dataset = tmp_path / "sample.csv.gz"
    dataset.write_bytes(b"synthetic dataset")
    results = pd.DataFrame(
        [
            {
                "experiment": "expanded_unweighted",
                "train_records": 24,
                "test_records": 12,
                "test_prevalence": 0.25,
                "average_precision": 0.8,
                "roc_auc": 0.9,
                "brier_score": 0.1,
                "overall_bias": 0.0,
                "mean_absolute_bin_gap": 0.02,
                "max_absolute_bin_gap": 0.04,
            }
        ]
    )

    report = build_final_evaluation_report(results, dataset)

    assert report["report_type"] == "final_out_of_time_evaluation"
    assert report["model"]["training_year"] == 2012
    assert report["model"]["calibration"] == "none"
    assert report["model"] == {
        "name": "expanded_unweighted",
        "estimator": "LogisticRegression",
        "training_year": 2012,
        "training_partition": "train",
        "feature_set": "expanded",
        "class_weight": None,
        "max_iter": 2000,
        "random_state": 42,
        "solver": "lbfgs",
        "calibration": "none",
    }
    assert report["training"] == {
        "year": 2012,
        "partition": "train",
        "records": 24,
    }
    assert report["test"]["records"] == 12
    assert report["test"]["prevalence"] == 0.25
    assert report["features"]["names"] == list(EXPANDED_FEATURES)
    assert report["features"]["numeric"] == list(EXPANDED_NUMERIC_FEATURES)
    assert report["features"]["categorical"] == list(EXPANDED_CATEGORICAL_FEATURES)
    assert report["preprocessing"] == {
        "numeric": {"imputation": "median", "scaling": "standard"},
        "categorical": {
            "imputation": "constant Missing category",
            "encoding": "one-hot",
            "unknown_categories": "ignore",
        },
    }
    assert report["test"]["year"] == 2014
    assert report["test"]["primary_metric"] == "average_precision"
    assert report["test"]["secondary_metrics"] == [
        "roc_auc",
        "brier_score",
        "overall_bias",
        "mean_absolute_bin_gap",
        "max_absolute_bin_gap",
    ]
    assert report["test"]["calibration_diagnostics"] == {
        "bins": 10,
        "strategy": "equal-frequency quantile",
    }
    assert report["test"]["metrics"] == {
        "average_precision": 0.8,
        "roc_auc": 0.9,
        "brier_score": 0.1,
        "overall_bias": 0.0,
        "mean_absolute_bin_gap": 0.02,
        "max_absolute_bin_gap": 0.04,
    }
    assert report["environment"] == get_environment_info()
    assert report["limitations"] == [
        "Resolved-outcome selection may bias observed loan outcomes.",
        "Historical cohort and lending conditions may shift over time.",
        "Feature availability at underwriting has not been fully verified.",
        "This is retrospective resolved-loan classification, not prospective default prediction.",
    ]
    assert report["test"]["threshold_optimization"] is False

    results.loc[0, "experiment"] = "expanded_balanced"
    with pytest.raises(ValueError, match="expanded_unweighted"):
        build_final_evaluation_report(results, dataset)
