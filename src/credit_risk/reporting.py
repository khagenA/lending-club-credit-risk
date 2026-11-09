"""Utilities for reproducible credit-risk experiment reports."""

import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import sklearn

from credit_risk.experiments import EXPERIMENTS


def get_environment_info() -> dict[str, str]:
    """Return software versions used for the experiment."""
    return {
        "python": platform.python_version(),
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
    }


def calculate_sha256(path: str | Path) -> str:
    """Calculate the SHA-256 checksum of a file."""
    digest = hashlib.sha256()

    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def build_validation_report(
    results: pd.DataFrame,
    dataset_path: str,
    train_count: int,
    validation_count: int,
    validation_rate: float | None = None,
) -> dict:
    """Build a reproducible chronological validation report."""
    configurations = {config.name: config for config in EXPERIMENTS}

    experiments = []

    for row in results.to_dict(orient="records"):
        name = row["experiment"]
        config = configurations[name]

        experiments.append(
            {
                "name": name,
                "feature_set": config.feature_set,
                "class_weight": config.class_weight,
                "random_state": config.random_state,
                "metrics": {
                    "roc_auc": float(row["roc_auc"]),
                    "average_precision": float(row["average_precision"]),
                    "brier_score": float(row["brier_score"]),
                    "overall_bias": float(row["overall_bias"]),
                    "mean_absolute_bin_gap": float(row["mean_absolute_bin_gap"]),
                    "max_absolute_bin_gap": float(row["max_absolute_bin_gap"]),
                },
            }
        )

    return {
        "report_type": "chronological_validation",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": dataset_path,
        "dataset_sha256": calculate_sha256(dataset_path),
        "environment": get_environment_info(),
        "training": {
            "year": 2012,
            "records": train_count,
        },
        "validation": {
            "year": 2013,
            "records": validation_count,
            "charged_off_rate": validation_rate,
        },
        "test": {
            "year": 2014,
            "evaluated": False,
        },
        "experiments": experiments,
    }


def save_validation_report(
    report: dict,
    output_path: str | Path,
) -> None:
    """Write the validation report as formatted JSON."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2, allow_nan=False)
        file.write("\n")


def build_calibration_report(
    results: pd.DataFrame,
    dataset_path: str | Path,
    model_count: int,
    calibration_count: int,
    validation_count: int,
) -> dict:
    """Build a report for chronological probability calibration."""
    expected_methods = {"uncalibrated", "sigmoid", "isotonic"}

    if set(results["method"]) != expected_methods:
        raise ValueError("Calibration report requires all three methods")

    metrics = (
        "roc_auc",
        "average_precision",
        "brier_score",
        "overall_bias",
        "mean_absolute_bin_gap",
        "max_absolute_bin_gap",
    )

    experiments = []

    for row in results.to_dict(orient="records"):
        experiments.append(
            {
                "method": row["method"],
                "metrics": {name: float(row[name]) for name in metrics},
            }
        )

    return {
        "report_type": "chronological_calibration",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": str(dataset_path),
        "dataset_sha256": calculate_sha256(dataset_path),
        "environment": get_environment_info(),
        "model_fitting": {
            "period": "2012-01 through 2012-08",
            "records": model_count,
        },
        "calibration": {
            "period": "2012-09 through 2012-12",
            "method": "held-out chronological",
            "records": calibration_count,
        },
        "validation": {
            "period": "2013",
            "records": validation_count,
        },
        "test": {
            "period": "2014",
            "evaluated": False,
        },
        "experiments": experiments,
    }
