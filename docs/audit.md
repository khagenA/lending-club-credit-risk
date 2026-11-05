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

## Open technical risks

- **Selection and censoring:** Filtering to final outcomes may overrepresent earlier-resolving loans.
- **Temporal generalization:** The initial split does not simulate later origination cohorts.
- **Prediction time:** The model does not yet specify a fixed outcome horizon or as-of date.
- **Data provenance:** Dataset snapshot, rights, and version checks are incomplete.
- **Responsible use:** Calibration, subgroup behavior, fairness, and operational constraints need assessment.
- **Security:** The repository's commit history must be inspected before public release.

No results from unrelated draft implementations have been treated as verified experiments.
