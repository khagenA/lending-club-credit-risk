# Development roadmap

This roadmap tracks the progress of my LendingClub credit-risk project, from the original baseline to a reproducible research and portfolio release.

The project currently uses a retrospective resolved-loan classification task. A prospective fixed-horizon default prediction model remains a separate research goal.

## v0.1 — Reproducible baseline

**Status: Completed**

Implemented a Python package with binary outcome mapping, an explicit feature allowlist, training-only preprocessing, Logistic Regression, and an initial stratified random train/test split.

The original experiment used a historical 2015 Q4 loan subset. Four automated tests passed during the initial implementation.

The initial model results are retained as historical reference results, not as out-of-time performance estimates.

## v0.2 — Historical data pipeline and chronological modeling

**Status: Implemented; final review pending**

Completed:

- Obtained and fingerprinted the historical accepted-loan dataset covering 2007–2018.
- Added memory-conscious extraction, profiling, schema validation, and cohort checks.
- Created a modeling cohort of 306,462 resolved, 36-month loans issued between 2012 and 2014.
- Implemented explicit baseline and expanded feature allowlists.
- Added strict numeric validation and feature-engineering tests.
- Built training-only numerical and categorical preprocessing pipelines.
- Compared six-feature and sixteen-feature Logistic Regression models.
- Implemented chronological training and validation experiments.
- Evaluated unweighted and class-balanced configurations.
- Added sigmoid and isotonic probability calibration experiments using separate chronological partitions.
- Generated JSON reports containing evaluation metrics, dataset checksums, and software environment information.
- Documented the modeling assumptions and known limitations.
- Verified 65 automated tests locally.

Remaining before finalizing Version 0.2:

- Complete the feature-timing and methodological review.
- Confirm that the README and experiment instructions are consistent with the implementation.
- Review the feature branch and merge the verified work into `develop`.

The 2014 cohort remains reserved for final held-out evaluation.

## v0.3 — Exploratory analysis

**Status: Planned**

- Revisit useful exploratory analysis from the original notebooks.
- Examine origination-year composition and outcome distributions.
- Explore borrower and credit characteristics.
- Investigate missingness, outliers, cohort shifts, and potential data drift.
- Create reproducible visualizations without using post-origination variables as predictors.
- Document the impact of sample restrictions on the analysis.

**Acceptance evidence:** Reproducible EDA notebook, reviewed visualizations, and documented findings.

## v0.4 — Advanced modeling and evaluation

**Status: Partially explored in v0.2; further work planned**

- Verify the availability of candidate features at the intended prediction point.
- Investigate a fixed prediction horizon and appropriate outcome-maturity rules.
- Reassess cohort construction to address outcome-selection and censoring concerns.
- Compare Logistic Regression with justified nonlinear baseline models.
- Examine model interpretation, temporal stability, and subgroup performance.
- Evaluate calibration and threshold trade-offs using a finalized protocol.
- Conduct the final held-out evaluation only after model selection is complete.

**Acceptance evidence:** A defensible prediction protocol, reproducible experiments, reviewed metrics, and documented limitations.

## v0.5 — Engineering and reproducibility

**Status: Partially implemented; further work planned**

- Strengthen dependency reproducibility and environment validation.
- Add GitHub Actions for automated testing and linting.
- Document data-processing and inference contracts.
- Improve logging, configuration management, and experiment artifact handling.
- Verify reproducibility from a fresh clone and environment.
- Consider a demonstration API only if the modeling assumptions justify it.

**Acceptance evidence:** Passing CI, verified setup instructions, and a documented end-to-end reproduction process.

## v1.0 — Portfolio release

**Status: Planned**

- Finalize README, methodology, results, and limitations.
- Review source-data provenance and redistribution rights.
- Review dependencies, privacy considerations, and Git history.
- Prepare a Kaggle notebook based on the verified implementation.
- Complete the final code, documentation, and reproducibility review before public release.

The project remains a research and portfolio demonstration. It is not a validated system for real lending decisions.