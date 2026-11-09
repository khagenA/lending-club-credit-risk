"""Tests for probability calibration diagnostics."""

import numpy as np
import pytest

from credit_risk.calibration import evaluate_calibration


def test_perfect_calibration():
    y = np.array([0, 0, 1, 1])
    probabilities = np.array([0.0, 0.0, 1.0, 1.0])

    table, summary = evaluate_calibration(
        y,
        probabilities,
        n_bins=2,
    )

    assert len(table) >= 1
    assert summary["records"] == 4
    assert summary["overall_bias"] == pytest.approx(0.0)
    assert summary["brier_score"] == pytest.approx(0.0)
    assert summary["mean_absolute_bin_gap"] == pytest.approx(0.0)


def test_overprediction_is_positive():
    y = np.array([0, 0, 0, 1])
    probabilities = np.array([0.3, 0.4, 0.5, 0.9])

    _, summary = evaluate_calibration(
        y,
        probabilities,
        n_bins=2,
    )

    assert summary["mean_predicted"] > summary["actual_rate"]
    assert summary["overall_bias"] > 0


@pytest.mark.parametrize(
    ("targets", "probabilities"),
    [
        ([0, 1], [0.5]),
        ([], []),
        ([0, 2], [0.2, 0.8]),
        ([0, 1], [0.2, 1.5]),
        ([0, 1], [0.2, np.nan]),
    ],
)
def test_invalid_calibration_inputs(targets, probabilities):
    with pytest.raises(ValueError):
        evaluate_calibration(targets, probabilities)


@pytest.mark.parametrize("n_bins", [0, -1])
def test_invalid_bin_count_value(n_bins):
    with pytest.raises(ValueError):
        evaluate_calibration(
            [0, 1],
            [0.2, 0.8],
            n_bins=n_bins,
        )


@pytest.mark.parametrize("n_bins", [2.5, True])
def test_invalid_bin_count_type(n_bins):
    with pytest.raises(TypeError):
        evaluate_calibration(
            [0, 1],
            [0.2, 0.8],
            n_bins=n_bins,
        )
