"""Calibration diagnostics for credit-risk probability predictions."""

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss


def evaluate_calibration(
    y_true,
    probabilities,
    n_bins: int = 10,
) -> tuple[pd.DataFrame, dict]:
    """Evaluate probability calibration using equal-frequency bins."""
    y = np.asarray(y_true)
    p = np.asarray(probabilities, dtype=float)

    if y.ndim != 1 or p.ndim != 1:
        raise ValueError("Inputs must be one-dimensional")

    if len(y) != len(p) or len(y) == 0:
        raise ValueError("Inputs must have equal, nonzero lengths")

    if not np.isin(y, [0, 1]).all():
        raise ValueError("Targets must be binary")

    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Probabilities must be finite and between 0 and 1")

    if not isinstance(n_bins, int) or isinstance(n_bins, bool):
        raise TypeError("n_bins must be an integer")

    if n_bins < 1:
        raise ValueError("n_bins must be a positive integer")

    observed, predicted = calibration_curve(
        y,
        p,
        n_bins=n_bins,
        strategy="quantile",
    )

    table = pd.DataFrame(
        {
            "bin": np.arange(1, len(observed) + 1),
            "mean_predicted": predicted,
            "observed_rate": observed,
        }
    )

    table["absolute_gap"] = (table["mean_predicted"] - table["observed_rate"]).abs()

    summary = {
        "records": len(y),
        "actual_rate": float(y.mean()),
        "mean_predicted": float(p.mean()),
        "overall_bias": float(p.mean() - y.mean()),
        "mean_absolute_bin_gap": float(table["absolute_gap"].mean()),
        "max_absolute_bin_gap": float(table["absolute_gap"].max()),
        "brier_score": float(brier_score_loss(y, p)),
    }

    return table, summary
