# Audit of the original LendingClub project

## Scope

I started with three notebooks, a raw CSV, a processed CSV, and a data dictionary from my earlier LendingClub analysis. This record explains the modeling issues identified during the initial review and the design changes made in the baseline package.

## Findings in the original analysis

| Finding | Implication | Response |
|---|---|---|
| The supplied raw file covers October–December 2015 | A random split cannot test multi-year generalization | Treat v0.1 as an in-period baseline only |
| The processed data retained `last_pymnt_amnt` | Repayment-time information can leak the outcome | Define a positive allowlist of candidate origination attributes |
| Feature selection preceded a clean held-out evaluation in the notebook workflow | Results can be optimistically biased | Fit all learned transformations on training data |
| Neural-network validation used test data | The test set was not independent of model development | Reserve separate validation and final-test data in future experiments |
| Some notebook outputs and reported metrics were inconsistent | Model comparisons are not reliable without reproduction | Regenerate metrics directly from tested code |

## Baseline design

Version 0.1 uses logistic regression with preprocessing inside a scikit-learn pipeline and a stratified 80/20 holdout. The response is **Charged Off versus Fully Paid among resolved loans**. This intentionally narrow task provides a repeatable reference point while I redesign the outcome definition and time-based validation.

The allowlist removes known servicing/outcome fields, but it is **not proof** that all selected predictors were available at origination. A field-by-field time-availability audit remains necessary.

## Version 0.2 follow-up

Version 0.2 addresses several issues identified during the original audit.

The expanded analysis uses 306,462 resolved, 36-month loans issued between 2012 and 2014.

The implementation includes:

- Explicit baseline and expanded feature allowlists.
- Strict numeric validation and tests for prohibited predictors.
- Training-only preprocessing inside scikit-learn pipelines.
- Chronological training (2012), validation (2013), and reserved test (2014) partitions.
- Logistic Regression comparisons using six and sixteen predictors.
- Separate chronological fitting and calibration partitions for sigmoid and isotonic calibration.
- Structured JSON reports containing model metrics, dataset checksums, and software versions.
- Automated tests covering extraction, validation, preprocessing, modeling, calibration, and reporting.

These improvements address several software and evaluation weaknesses found in the original work. They do not eliminate all statistical or methodological limitations.

The frozen final evaluation was run once on the reserved 2014 test cohort after the model and protocol were finalized. The cohort was not used to fit, select, or tune the model or calibration method. Its results are reported as the project's out-of-time test results and must not be reused for further model selection or tuning.

The retrospective resolved-outcome target remains unchanged. A prospective fixed-horizon default prediction task would require a different cohort definition and outcome-observation protocol.

## Remaining technical risks

- **Selection and censoring:** Restricting the dataset to resolved loans creates potential outcome-selection bias. This has not been eliminated.
- **Prediction time:** The study approximates origination-time information, but the exact availability of every selected feature at underwriting has not been fully verified.
- **Outcome definition:** The current target represents eventual charge-off rather than default within a fixed observation horizon.
- **Temporal generalization:** Chronological validation improves the evaluation design, but changes in borrower populations and lending conditions remain relevant.
- **Probability calibration:** Sigmoid calibration improved probability accuracy on the 2013 validation cohort. Stability across additional periods has not been established.
- **Data provenance:** Dataset checksums and software versions are recorded. Source licensing, redistribution rights, and broader provenance documentation require review.
- **Responsible use:** Subgroup performance, fairness, model stability, and operational suitability have not been established.
- **Security:** The repository's complete commit history should be reviewed before public release.

Version 0.2 remains a reproducible historical modeling study rather than a validated underwriting system.

No results from unrelated draft implementations have been treated as verified experiments.
