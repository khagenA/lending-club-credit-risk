"""Chronological probability calibration experiments."""

from pathlib import Path

import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import average_precision_score, roc_auc_score

from credit_risk.calibration import evaluate_calibration
from credit_risk.experiment_runner import make_model
from credit_risk.experiments import get_experiment
from credit_risk.features import select_expanded_features
from credit_risk.reporting import (
    build_calibration_report,
    save_validation_report,
)

DATA_PATH = Path("data/processed/cohort_audit_v2.csv.gz")
CALIBRATION_CUTOFF = pd.Timestamp("2012-09-01")


def split_calibration_data(
    data: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Separate model fitting, calibration, and validation by issue month."""
    selected = data.loc[data["split"].isin(["train", "validation"])].copy()

    training = selected.loc[selected["split"] == "train"].copy()
    validation = selected.loc[selected["split"] == "validation"].copy()

    issue_month = pd.to_datetime(
        training["issue_d"],
        format="%b-%Y",
        errors="raise",
    )

    model_data = training.loc[issue_month < CALIBRATION_CUTOFF].copy()
    calibration_data = training.loc[issue_month >= CALIBRATION_CUTOFF].copy()

    if any(part.empty for part in (model_data, calibration_data, validation)):
        raise ValueError("One or more chronological partitions are empty")

    for partition in (model_data, calibration_data, validation):
        if partition["target"].nunique() != 2:
            raise ValueError("Each partition must contain both target classes")

    if not pd.to_datetime(validation["issue_d"], format="%b-%Y").dt.year.eq(2013).all():
        raise ValueError("Validation records must originate in 2013")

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
    model_data, calibration_data, validation = split_calibration_data(data)

    X_train = select_expanded_features(model_data)
    X_calibration = select_expanded_features(calibration_data)
    X_validation = select_expanded_features(validation)

    y_train = model_data["target"].astype(int)
    y_calibration = calibration_data["target"].astype(int)
    y_validation = validation["target"].astype(int)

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


def main() -> None:
    """Run calibration experiments and save their results."""
    results = run_calibration_experiment()

    print("\n2013 VALIDATION — CALIBRATION COMPARISON")
    print(results.round(4).to_string(index=False))

    # Derive reporting counts from the same chronological split.
    split_data = pd.read_csv(
        DATA_PATH,
        compression="gzip",
        usecols=["split", "issue_d", "target"],
    )

    model_data, calibration_data, validation = split_calibration_data(split_data)

    report = build_calibration_report(
        results=results,
        dataset_path=DATA_PATH,
        model_count=len(model_data),
        calibration_count=len(calibration_data),
        validation_count=len(validation),
    )

    output_path = Path("reports/calibration_results.json")
    save_validation_report(report, output_path)

    print(f"\nReport saved to: {output_path}")
    print("Model fitting: Jan-Aug 2012")
    print("Calibration fitting: Sep-Dec 2012")
    print("Validation: 2013")
    print("2014 test data was excluded from this experiment.")


if __name__ == "__main__":
    main()
