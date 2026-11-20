# Project audit record

This document records the main quality issues found in the original analysis and the changes made to address them. It is a historical record; the current method and results are documented in [methodology.md](methodology.md).

## Original analysis

The initial study used a 2015 Q4 subset and random train/test split. Its notebook workflow included a repayment-time field (`last_pymnt_amnt`), feature selection before a clean holdout, and neural-network validation against test data. Some notebook outputs and reported metrics were inconsistent. These issues made the original results difficult to interpret as independent performance estimates.

The v0.1 baseline was retained as project history, but its metrics are not directly comparable with the later chronological study because the data and split differ. Its original results have not been independently reproduced from the current environment.

## Quality controls added

The later pipeline introduced:

- A reproducible extraction and cohort validation workflow with dataset profiling and checksums.
- Explicit feature allowlists and checks for prohibited outcome and repayment fields.
- Preprocessing fitted on training observations only.
- Chronological 2012 training, 2013 validation, and 2014 final evaluation partitions.
- Separate experiments for baseline and expanded features, class weighting, and calibration.
- Structured JSON reports recording settings, metrics, dataset fingerprint, and software versions.
- Automated tests for extraction, cohort rules, feature policy, preprocessing, modeling, calibration, and reporting.

These controls reduce known evaluation and implementation risks. They do not remove selection bias, establish feature availability at underwriting, or prove performance on future applicants.

## Recorded evidence

The checked-in reports provide the experiment record:

- `reports/data_profile.json` — source profile, origination-year and status counts, missing values, and potential leakage fields. It does not report charged-off counts for the filtered modeling cohort.
- `reports/validation_results.json` — four 2013 model comparisons; 2014 marked unevaluated in this report.
- `reports/calibration_results.json` — separate 2013 calibration comparisons; 2014 marked unevaluated.
- `reports/final_evaluation_results.json` — frozen candidate settings and one-time 2014 results.

The final report records a SHA-256 dataset fingerprint, software versions, feature list, preprocessing choices, training count, test count, metrics, and limitations. Its recorded results are Average Precision 0.2105, ROC-AUC 0.6439, and Brier score 0.1150. The protocol and one-time evaluation are described in [methodology.md](methodology.md). The 2014 cohort remains closed to further selection or tuning.

## Remaining risks

- **Resolved outcomes:** excluding loans without final outcomes may bias the cohort.
- **Feature timing:** the exact availability of each predictor at underwriting has not been fully verified.
- **Historical shift:** later borrower populations and lending conditions may differ.
- **Data rights:** the mirror's licensing label does not resolve upstream rights or terms; see [data/README.md](../data/README.md).
- **Responsible use:** fairness, stability, and operational suitability have not been established.

The repository documents a historical research study, not a validated lending system.
