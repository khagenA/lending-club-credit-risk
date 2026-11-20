# Project roadmap

This roadmap tracks completed milestones and focused follow-up work. The current task is historical classification of loans with resolved outcomes. A prospective default prediction study would require a different outcome definition and observation window.

## Completed milestones

### v0.1 — Reproducible baseline

Created a Python package with target mapping, an explicit feature allowlist, training-only preprocessing, Logistic Regression, and an initial stratified split. The original 2015 Q4 results remain historical reference results and are not directly comparable with later chronological results.

### v0.2 — Historical pipeline and chronological experiments

Built the extraction and cohort pipeline for the 2007–2018 source data. Added profiling, schema and cohort checks, baseline and expanded feature sets, training-only preprocessing, chronological validation, class-weight comparisons, calibration experiments, aggregate JSON reports, and automated tests. The selected cohort contains 306,462 resolved 36-month loans issued from 2012 through 2014.

### v0.3 — Exploratory analysis

Added the exploratory analysis notebook at `notebooks/01_exploratory_analysis.ipynb`, covering cohort composition, outcomes, borrower and credit characteristics, missingness, outliers, and year-to-year differences.

### v0.4 — Final candidate and evaluation

Froze expanded, unweighted Logistic Regression fitted on 2012 and selected using 2013 validation. Evaluated the frozen candidate once on the 2014 out-of-time cohort and recorded the result in `reports/final_evaluation_results.json`. The 2014 cohort is closed to model selection and tuning.

### v1.0.0 — Portfolio release

`v1.0.0` is an existing tagged and published release. These documentation improvements are subsequent work and are not part of that original release snapshot. Raw and processed loan-level datasets are not included in the repository.

## Future work

- Review whether each feature was available at the original lending decision.
- Verify the reproduction steps from a clean environment without rerunning the closed 2014 evaluation.
- Resolve source-data terms before considering any data redistribution; see `data/README.md`.
- Consider continuous integration (CI) for automated tests and linting.
- If pursuing prospective default prediction, define a new prediction point, eligible population, outcome horizon, and label-maturity rules.

Any future modeling work should use a separately approved protocol and should not use the 2014 cohort to tune or select the current model.
