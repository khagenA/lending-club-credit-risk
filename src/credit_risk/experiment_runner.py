"""Run chronological LendingClub credit-risk experiments."""

import argparse
from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from credit_risk.calibration import evaluate_calibration
from credit_risk.cohort import split_development_data
from credit_risk.experiments import EXPERIMENTS
from credit_risk.features import (
    select_engineered_baseline_features,
    select_expanded_features,
)
from credit_risk.preprocessing import (
    make_expanded_pipeline_preprocessor,
)
from credit_risk.reporting import build_validation_report, save_validation_report

DATA_PATH = Path("data/processed/cohort_audit_v2.csv.gz")
VALIDATION_REPORT_PATH = Path("reports/validation_results.json")


def make_model(config):
    """Build an unfitted model for the selected experiment."""
    if config.feature_set == "baseline":
        preprocessing = StandardScaler()
    elif config.feature_set == "expanded":
        preprocessing = make_expanded_pipeline_preprocessor()
    else:
        raise ValueError(f"Unknown feature set: {config.feature_set}")

    return Pipeline(
        steps=[
            ("preprocessing", preprocessing),
            (
                "classifier",
                LogisticRegression(
                    solver="lbfgs",
                    max_iter=2000,
                    class_weight=config.class_weight,
                    random_state=config.random_state,
                ),
            ),
        ]
    )


def run_experiments(data_path=DATA_PATH):
    """Fit on 2012 loans and evaluate on 2013 loans."""
    data = pd.read_csv(data_path, compression="gzip", low_memory=False)
    return _evaluate_validation(*split_development_data(data))


def _evaluate_validation(train: pd.DataFrame, validation: pd.DataFrame) -> pd.DataFrame:
    y_train = train["target"]
    y_validation = validation["target"]
    results = []

    for config in EXPERIMENTS:
        print(f"\nRunning: {config.name}", flush=True)

        if config.feature_set == "baseline":
            X_train = select_engineered_baseline_features(train)
            X_validation = select_engineered_baseline_features(validation)
            if X_train.isna().any().any() or X_validation.isna().any().any():
                raise ValueError("Baseline features must not contain missing values")
        else:
            X_train = select_expanded_features(train)
            X_validation = select_expanded_features(validation)

        model = make_model(config)

        # Fitting happens exclusively on 2012 training records.
        model.fit(X_train, y_train)

        # Validation records are transformed without refitting.
        probabilities = model.predict_proba(X_validation)[:, 1]
        _, calibration_summary = evaluate_calibration(
            y_validation,
            probabilities,
            n_bins=10,
        )

        results.append(
            {
                "experiment": config.name,
                "roc_auc": roc_auc_score(
                    y_validation,
                    probabilities,
                ),
                "average_precision": average_precision_score(
                    y_validation,
                    probabilities,
                ),
                "brier_score": brier_score_loss(
                    y_validation,
                    probabilities,
                ),
                "overall_bias": calibration_summary["overall_bias"],
                "mean_absolute_bin_gap": calibration_summary["mean_absolute_bin_gap"],
                "max_absolute_bin_gap": calibration_summary["max_absolute_bin_gap"],
            }
        )

    return pd.DataFrame(results)


def evaluate_final_candidate(data: pd.DataFrame) -> tuple[pd.DataFrame, Pipeline]:
    """Fit the frozen candidate on 2012 and evaluate once on 2014."""
    train = data.loc[data["split"] == "train"].copy()
    test = data.loc[data["split"] == "test"].copy()

    if train.empty or test.empty:
        raise ValueError("Training or test partition is empty")

    train_years = pd.to_datetime(train["issue_d"], format="%b-%Y").dt.year
    test_years = pd.to_datetime(test["issue_d"], format="%b-%Y").dt.year
    if not train_years.eq(2012).all() or not test_years.eq(2014).all():
        raise ValueError("Final evaluation requires 2012 training and 2014 test loans")

    y_train = train["target"].astype(int)
    y_test = test["target"].astype(int)
    if set(y_train.unique()) != {0, 1} or set(y_test.unique()) != {0, 1}:
        raise ValueError("Training and test targets must each contain both classes")

    config = next(
        config for config in EXPERIMENTS if config.name == "expanded_unweighted"
    )
    X_train = select_expanded_features(train)
    X_test = select_expanded_features(test)
    model = make_model(config)
    model.fit(X_train, y_train)
    probabilities = model.predict_proba(X_test)[:, 1]
    _, calibration_summary = evaluate_calibration(y_test, probabilities, n_bins=10)

    results = pd.DataFrame(
        [
            {
                "experiment": config.name,
                "train_records": len(y_train),
                "test_records": len(y_test),
                "test_prevalence": calibration_summary["actual_rate"],
                "roc_auc": roc_auc_score(y_test, probabilities),
                "average_precision": average_precision_score(y_test, probabilities),
                "brier_score": brier_score_loss(y_test, probabilities),
                "overall_bias": calibration_summary["overall_bias"],
                "mean_absolute_bin_gap": calibration_summary["mean_absolute_bin_gap"],
                "max_absolute_bin_gap": calibration_summary["max_absolute_bin_gap"],
            }
        ]
    )
    return results, model


def run_final_evaluation(data_path=DATA_PATH):
    """Load the cohort and run the frozen 2012-to-2014 evaluation."""
    data = pd.read_csv(data_path, compression="gzip", low_memory=False)
    return evaluate_final_candidate(data)


def main(argv: list[str] | None = None) -> None:
    """Run validation experiments and save a structured report."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--final-test",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--output", type=Path, default=VALIDATION_REPORT_PATH)
    args = parser.parse_args(argv)

    if args.final_test:
        parser.error(
            "The 2014 final evaluation is closed. See reports/final_evaluation_results.json."
        )

    data = pd.read_csv(args.data, compression="gzip", low_memory=False)
    train, validation = split_development_data(data)
    results = _evaluate_validation(train, validation)

    print("\nVALIDATION RESULTS (2013)")
    print(results.round(4).to_string(index=False))

    validation_rate = validation["target"].mean()
    report = build_validation_report(
        results=results,
        dataset_path=str(args.data),
        train_count=len(train),
        validation_count=len(validation),
        validation_rate=float(validation_rate),
    )

    save_validation_report(report, args.output)

    print(f"\nValidation charged-off rate: {validation_rate:.2%}")
    print(f"Report saved to: {args.output}")
    print("2014 test data was not used for fitting or evaluation.")


if __name__ == "__main__":
    main()
