# Development roadmap

This roadmap tracks the progress of my LendingClub credit-risk project, from the original baseline to a reproducible research and portfolio release.

The project currently uses a retrospective resolved-loan classification task. A prospective fixed-horizon default prediction model remains a separate research goal.

## v0.1 — Reproducible baseline

**Status: Completed**

Implemented a Python package with binary outcome mapping, an explicit feature allowlist, training-only preprocessing, Logistic Regression, and an initial stratified random train/test split.

The original experiment used a historical 2015 Q4 loan subset. Four automated tests passed during the initial implementation.

The initial model results are retained as historical reference results, not as out-of-time performance estimates.

## v0.2 — Historical data pipeline and chronological modeling

**Status: Completed**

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

The 2014 cohort remains reserved for the Version 0.4 final evaluation.

## v0.3 — Exploratory analysis

**Status: Completed and merged into develop**

- Added a reproducible exploratory analysis notebook.
- Examined origination-year composition, outcomes, borrower and credit characteristics, missingness, outliers, and cohort shifts.
- Created visualizations without using post-origination variables as predictors and documented sample restrictions.

**Acceptance evidence:** `notebooks/01_exploratory_analysis.ipynb` and the exploratory-analysis commit on `develop`.

## v0.4 — Final model selection and evaluation

**Status: Protocol and implementation prepared; reserved evaluation pending review**

- Use expanded unweighted Logistic Regression, fit on all 2012 training records.
- Use 2013 exclusively for model selection, with Average Precision primary and ROC-AUC, Brier score, and calibration diagnostics secondary.
- Keep the existing sigmoid and isotonic experiments as supporting research; do not calibrate the final candidate or optimize a threshold.
- Freeze the feature allowlist, preprocessing, classifier settings, metrics, and evaluation rules before the one-time 2014 evaluation.
- Document final results and limitations after review of the implementation.

**Acceptance evidence:** Approved protocol, passing checks, and a reviewed final out-of-time report produced only after authorization to access the reserved cohort.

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
