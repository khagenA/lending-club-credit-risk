"""Run chronological LendingClub credit-risk experiments."""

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
from credit_risk.experiments import EXPERIMENTS
from credit_risk.features import (
    select_engineered_baseline_features,
    select_expanded_features,
)
from credit_risk.preprocessing import (
    make_expanded_pipeline_preprocessor,
)
from credit_risk.reporting import (
    build_validation_report,
    save_validation_report,
)

DATA_PATH = Path("data/processed/cohort_audit_v2.csv.gz")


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
                    max_iter=2000,
                    class_weight=config.class_weight,
                    random_state=config.random_state,
                ),
            ),
        ]
    )


def run_experiments(data_path=DATA_PATH):
    """Fit on 2012 loans and evaluate on 2013 loans."""
    data = pd.read_csv(
        data_path,
        compression="gzip",
        low_memory=False,
    )

    train = data.loc[data["split"] == "train"].copy()
    validation = data.loc[data["split"] == "validation"].copy()

    if train.empty or validation.empty:
        raise ValueError("Training or validation partition is empty")

    y_train = train["target"].astype(int)
    y_validation = validation["target"].astype(int)

    if set(y_train.unique()) != {0, 1}:
        raise ValueError("Training target must contain both classes")

    results = []

    for config in EXPERIMENTS:
        print(f"\nRunning: {config.name}", flush=True)

        if config.feature_set == "baseline":
            X_train = select_engineered_baseline_features(train)
            X_validation = select_engineered_baseline_features(validation)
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


def main():
    """Run validation experiments and save a structured report."""
    results = run_experiments()

    print("\nVALIDATION RESULTS (2013)")
    print(results.round(4).to_string(index=False))

    # Read split metadata without loading model features again.
    split_data = pd.read_csv(
        DATA_PATH,
        compression="gzip",
        usecols=["split", "target"],
    )

    train_count = int((split_data["split"] == "train").sum())
    validation_count = int((split_data["split"] == "validation").sum())

    validation_rate = split_data.loc[
        split_data["split"] == "validation", "target"
    ].mean()

    report = build_validation_report(
        results=results,
        dataset_path=str(DATA_PATH),
        train_count=train_count,
        validation_count=validation_count,
        validation_rate=float(validation_rate),
    )

    output_path = Path("reports/validation_results.json")
    save_validation_report(report, output_path)

    print(f"\nValidation charged-off rate: {validation_rate:.2%}")
    print(f"Report saved to: {output_path}")
    print("2014 test data was not used for fitting or evaluation.")


if __name__ == "__main__":
    main()
