# Public-release readiness review

I reviewed `main` at `04bb9ed` against the published `v1.0.0` tag. The frozen 2014 report is byte-for-byte identical to the tagged copy. I did not rerun that evaluation or use its results to select any settings.

## Quality and study checks

- On clean Windows Python 3.13.12, the baseline package installed successfully. Its suite had 68 passes and one failure after scikit-learn 1.10.0 changed the default solver to `auto`. I made the recorded `lbfgs` choice explicit. The review branch passed 84 tests, `pip check`, Ruff linting, and Ruff formatting.
- I smoke-tested the README extraction, validation, and calibration commands with synthetic data. On the existing local cohort and recorded numerical stack, both 2013 reports reproduced the archived cohort fingerprint, partition counts, and metrics within an absolute tolerance of `1e-8`.
- The extractor retains the resolved 36-month cohort and checks selected loan IDs for completeness and uniqueness. The development entry points now validate split labels against origination years and check development targets before fitting. The chronological allowlists exclude payment and outcome fields. Tests cover missing values, validation-only categories, and training-only preprocessing.
- Calibration still fits the classifier on January–August 2012 and uses September–December 2012 for calibration. Validation and calibration both score 2013. The CLI rejects the former final-test option, and the report writer requires a new destination for frozen output. CI compares the archived report to the release tag and uses synthetic data for tests.
- The Python package still declares `0.1.0` in both the tag and the review branch. GitHub's `v1.0.0` release has no uploaded package assets. I documented the difference and added constraints for the recorded NumPy, pandas, and scikit-learn versions. Transitive dependencies and platform-specific numerical libraries are not locked. The compressed cohort fingerprint identifies the exact artifact and can differ after re-extraction because gzip embeds metadata.

## Publication considerations

- I inventoried tracked files and the 21 commits reachable from locally available refs, including all observed GitHub branches and the release tag. A redacted Gitleaks scan and a supplemental content check detected no credentials. I found no tracked raw or processed loan-level files. The checked-in notebook results are aggregate tables and plots, and the release has no uploaded assets.
- Historical commit and tag metadata include non-noreply email addresses. Review that exposure before changing visibility. The repository has no software license, so the maintainer should decide what reuse rights to grant. The Kaggle mirror's CC0 label does not establish upstream rights to redistribute the loan data. [GitHub licensing guidance](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/licensing-a-repository) · [Data provenance](../data/README.md)
- This remains retrospective classification of resolved loans. Outcome selection, eventual-label availability, incomplete verification of underwriting-time predictors, and a single historical out-of-time cohort limit the findings. The study does not establish prospective default prediction, fairness, or suitability for lending decisions.
