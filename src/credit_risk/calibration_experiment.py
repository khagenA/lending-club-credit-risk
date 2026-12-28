"""Chronological probability calibration experiments."""

import argparse
from pathlib import Path

import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import average_precision_score, roc_auc_score

from credit_risk.calibration import evaluate_calibration
from credit_risk.cohort import split_development_data
from credit_risk.experiment_runner import DATA_PATH, make_model
from credit_risk.experiments import get_experiment
from credit_risk.features import select_expanded_features
from credit_risk.reporting import (
    build_calibration_report,
    save_validation_report,
)

CALIBRATION_REPORT_PATH = Path("reports/calibration_results.json")
CALIBRATION_CUTOFF = pd.Timestamp("2012-09-01")


def split_calibration_data(
    data: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Separate model fitting, calibration, and validation by issue month."""
    training, validation = split_development_data(data)

    issue_month = pd.to_datetime(
        training["issue_d"],
        format="%b-%Y",
        errors="raise",
    )

    model_data = training.loc[issue_month < CALIBRATION_CUTOFF].copy()
    calibration_data = training.loc[issue_month >= CALIBRATION_CUTOFF].copy()

    if any(part.empty for part in (model_data, calibration_data, validation)):
        raise ValueError("One or more chronological partitions are empty")

    for partition in (model_data, calibration_data):
        if partition["target"].nunique() != 2:
            raise ValueError("Each partition must contain both target classes")

    return model_data, calibration_data, validation


def run_calibration_experiment(
    data_path: str | Path = DATA_PATH,
) -> pd.DataFrame:
    """Fit, calibrate, and evaluate on separate chronological cohorts."""
    data = pd.read_csv(
        data_path,
        compression="gzip",
        low_memory=False,
    )
    return _compare_calibration_methods(*split_calibration_data(data))


def _compare_calibration_methods(
    model_data: pd.DataFrame,
    calibration_data: pd.DataFrame,
    validation: pd.DataFrame,
) -> pd.DataFrame:
    X_train = select_expanded_features(model_data)
    X_calibration = select_expanded_features(calibration_data)
    X_validation = select_expanded_features(validation)

    y_train = model_data["target"]
    y_calibration = calibration_data["target"]
    y_validation = validation["target"]

    config = get_experiment("expanded_unweighted")
    base_model = make_model(config)

    # Fit preprocessing and classifier only on Jan-Aug 2012.
    base_model.fit(X_train, y_train)

    models = {"uncalibrated": base_model}

    # FrozenEstimator prevents refitting the already-trained classifier.
    for method in ("sigmoid", "isotonic"):
        calibrator = CalibratedClassifierCV(
            estimator=FrozenEstimator(base_model),
            method=method,
        )

        # Fit calibration mapping only on Sep-Dec 2012.
        calibrator.fit(X_calibration, y_calibration)
        models[method] = calibrator

    results = []

    for name, model in models.items():
        probabilities = model.predict_proba(X_validation)[:, 1]

        _, summary = evaluate_calibration(
            y_validation,
            probabilities,
            n_bins=10,
        )

        results.append(
            {
                "method": name,
                "roc_auc": roc_auc_score(y_validation, probabilities),
                "average_precision": average_precision_score(
                    y_validation, probabilities
                ),
                "brier_score": summary["brier_score"],
                "overall_bias": summary["overall_bias"],
                "mean_absolute_bin_gap": summary["mean_absolute_bin_gap"],
                "max_absolute_bin_gap": summary["max_absolute_bin_gap"],
            }
        )

    return pd.DataFrame(results)


def main(argv: list[str] | None = None) -> None:
    """Run calibration experiments and save their results."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--output", type=Path, default=CALIBRATION_REPORT_PATH)
    args = parser.parse_args(argv)

    data = pd.read_csv(args.data, compression="gzip", low_memory=False)
    model_data, calibration_data, validation = split_calibration_data(data)
    results = _compare_calibration_methods(model_data, calibration_data, validation)

    print("\n2013 VALIDATION — CALIBRATION COMPARISON")
    print(results.round(4).to_string(index=False))

    report = build_calibration_report(
        results=results,
        dataset_path=args.data,
        model_count=len(model_data),
        calibration_count=len(calibration_data),
        validation_count=len(validation),
    )

    save_validation_report(report, args.output)

    print(f"\nReport saved to: {args.output}")
    print("Model fitting: Jan-Aug 2012")
    print("Calibration fitting: Sep-Dec 2012")
    print("Validation: 2013")
    print("2014 test data was excluded from this experiment.")


if __name__ == "__main__":
    main()
