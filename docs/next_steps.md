# Development roadmap

This roadmap records planned technical milestones for the LendingClub credit-risk study. Features listed as planned are not part of the current baseline.

## v0.1 — Reproducible baseline

**Implemented:** Python package, resolved-loan target mapping, candidate origination-feature allowlist, training-only preprocessing, logistic regression, initial metrics, and four unit tests.

**Verified locally:** Four tests passed and Ruff lint/format checks passed on Windows with Python 3.13.12. The initial metrics were reported from a separate local run on the historical 2015 Q4 dataset.

## v0.2 — Data provenance and validation

- Obtain and fingerprint the accepted-loan 2007–2018 dataset.
- Add memory-conscious data loading and schema validation.
- Measure missingness, duplicates, origination-date coverage, and loan-status distributions.
- Audit fields for origination-time availability and outcome leakage.
- Investigate observation cutoffs and loan-outcome maturity.

**Acceptance evidence:** Validation reports and automated tests on the chosen dataset version.

## v0.3 — Exploratory analysis

- Revisit the useful EDA from my original notebooks.
- Plot vintage composition, class rates, distributions, missingness, and potential drift.
- Document sample restrictions and avoid using outcome-derived variables as predictors.

**Acceptance evidence:** Reproducible notebook and reviewed visualizations.

## v0.4 — Modeling and evaluation

- Define a prediction point and defensible outcome horizon.
- Use chronological training, validation, and test cohorts where the data allows.
- Compare logistic regression with justified nonlinear baselines.
- Evaluate ranking, calibration, threshold trade-offs, and relevant subgroups.

**Acceptance evidence:** Reproducible experiment configuration, results, and limitations.

## v0.5 — Engineering

- Strengthen tests, dependency reproducibility, and GitHub Actions.
- Document inference contracts and data validation.
- Consider a demonstration API only after the modeling assumptions are validated.

**Acceptance evidence:** Passing CI and a documented local reproduction path.

## v1.0 — Portfolio release

- Finalize README, methodology, results, limitations, and project attribution.
- Verify dataset rights, privacy, dependency licenses, and Git history.
- Prepare a Kaggle notebook grounded in the same verified workflow.
- Publish only after a final code and documentation review.
