# Lending Club Credit Risk Prediction

**Python · Machine Learning · Credit Risk · Reproducible Analysis**

## Overview

This project revisits my first machine learning study: predicting repayment outcomes from historical LendingClub loans. I am rebuilding the analysis as a reproducible Python project, with a stronger emphasis on data leakage, chronological evaluation, probability calibration, and clear documentation.

The classification task distinguishes historical loans marked **Fully Paid** from those marked **Charged Off**.

This is a retrospective, resolved-loan classification study, not an estimate of default probability for all new applicants. A longer-term goal is to investigate credit risk at a defined prediction point using appropriately matured loan outcomes.

## Current scope — v0.4

Version 0.4 freezes the final candidate and evaluation protocol for the existing chronological study. It does not change the cohort or the resolved-loan target.

The analysis uses historical LendingClub accepted-loan data, with a modeling cohort restricted to:

- Loans issued between 2012 and 2014
- 36-month loan terms
- Final outcomes of Fully Paid or Charged Off

The resulting cohort contains **306,462 loans**, including 40,596 charged-off loans.

The pipeline:

- Extracts and validates the historical modeling cohort.
- Uses explicit feature allowlists to reduce leakage risk.
- Compares a six-feature numerical baseline with a 16-feature expanded model.
- Fits imputation, scaling, and categorical encoding using training observations only.
- Evaluates Logistic Regression using chronological train and validation partitions.
- Compares unweighted and class-balanced configurations.
- Evaluates sigmoid and isotonic probability calibration using a separate chronological calibration partition.
- Produces structured JSON reports with dataset checksums, experiment settings, and software versions.
- Includes automated tests covering data processing, feature selection, preprocessing, modeling, calibration, and reporting.

The final candidate is expanded, unweighted Logistic Regression fitted on all 2012 training loans. Average Precision is the primary selection metric on 2013; ROC-AUC, Brier score, and calibration diagnostics are secondary. The separate sigmoid and isotonic experiments remain supporting research and are not part of the final candidate. No classification threshold is optimized. The frozen protocol has now been evaluated once on the 2014 cohort; those out-of-time results are reported below.

### Chronological evaluation

| Partition | Origination year | Loans |
|---|---|---:|
| Training | 2012 | 43,470 |
| Validation | 2013 | 100,422 |
| Out-of-time test | 2014 | 162,570 |

The 2014 cohort was not used to fit, select, or tune the model or calibration method, and no threshold was optimized. After the protocol was frozen, the cohort was used once to score the final model and calculate the final calibration diagnostics.

## Version 0.2 validation results

Four Logistic Regression configurations were evaluated on the 2013 validation cohort.

| Model | ROC-AUC | Average precision | Brier score |
|---|---:|---:|---:|
| Baseline, unweighted | 0.6254 | 0.1802 | 0.1063 |
| Baseline, balanced | 0.6249 | 0.1800 | 0.2511 |
| Expanded, unweighted | **0.6465** | **0.1943** | **0.1053** |
| Expanded, balanced | 0.6459 | 0.1931 | 0.2417 |

The expanded, unweighted model achieved the best validation results among these configurations.

### Probability calibration

A separate experiment fitted the expanded classifier on January–August 2012, used September–December 2012 for calibration, and evaluated the alternatives on 2013 data.

| Method | ROC-AUC | Brier score | Calibration bias |
|---|---:|---:|---:|
| Uncalibrated | 0.6412 | 0.1063 | +2.90 pp |
| Sigmoid | 0.6412 | **0.1053** | +0.69 pp |
| Isotonic | 0.6404 | 0.1054 | +0.69 pp |

Sigmoid calibration improved probability accuracy in this experiment while preserving the reported ranking performance.

The calibration experiment uses a smaller classifier-training sample than the main model comparison, so its results are evaluated separately.

These findings are historical validation results, not evidence of production-ready credit-risk prediction.

## Version 0.4 final out-of-time results

I evaluated the frozen expanded, unweighted Logistic Regression once on the 2014 out-of-time cohort. It was fitted on all 43,470 training loans from 2012. The 2013 validation cohort was used only for development and model selection.

| Metric | 2013 validation | 2014 out-of-time |
|---|---:|---:|
| Charged-off prevalence | 12.33% | 13.73% |
| Average Precision | 0.1943 | 0.2105 |
| ROC-AUC | 0.6465 | 0.6439 |
| Brier score | 0.1053 | 0.1150 |
| Overall calibration bias | +1.63 pp | +0.76 pp |
| Mean absolute calibration-bin gap | 1.63 pp | 0.88 pp |
| Maximum absolute calibration-bin gap | 2.80 pp | 2.47 pp |

Average Precision is higher on 2014, but its value depends in part on class prevalence, which rose from 12.33% to 13.73%; I do not interpret that increase alone as improved discrimination. ROC-AUC is nearly unchanged. The 2014 Brier score is worse, indicating weaker overall probability accuracy, while calibration bias and quantile-bin gaps are smaller. Discrimination and calibration therefore tell different parts of the result.

Both cohorts contain resolved loans only. Outcome-selection bias, historical cohort shifts, and uncertainty about feature availability at underwriting limit generalization. These metrics describe retrospective resolved-loan classification, not prospective default risk.

## Initial baseline — v0.1

The initial study used a historical subset of loans issued during October–December 2015 and an 80/20 stratified random train/test split.

The original local experiment reported:

| Metric | Initial value |
|---|---:|
| Training examples | 85,708 |
| Test examples | 21,427 |
| Charged-off rate in test set | 19.97% |
| ROC-AUC | 0.7324 |
| Average precision | 0.4112 |
| Brier score | 0.1410 |

These results should be independently reproduced from the final committed environment.

They are retained as part of the project's development history and are **not directly comparable** with Version 0.2 because the datasets and evaluation strategies differ.

## Technology

Python, pandas, NumPy, scikit-learn, Matplotlib, pytest, Ruff, and Git.

The Version 0.2 experiments were verified with Python 3.13.12, pandas 2.3.3, and scikit-learn 1.9.1.

## Repository structure

```text
lending-club-credit-risk/
├── data/
│   └── README.md
├── docs/
│   ├── audit.md
│   ├── methodology.md
│   └── next_steps.md
├── reports/
│   ├── data_profile.json
│   ├── validation_results.json
│   ├── calibration_results.json
│   └── final_evaluation_results.json
├── src/credit_risk/
│   ├── calibration.py
│   ├── calibration_experiment.py
│   ├── cohort.py
│   ├── data.py
│   ├── experiment_runner.py
│   ├── experiments.py
│   ├── extraction.py
│   ├── feature_policy.py
│   ├── features.py
│   ├── model.py
│   ├── preprocessing.py
│   ├── profiling.py
│   ├── reporting.py
│   ├── train.py
│   └── validation.py
├── tests/
├── pyproject.toml
└── README.md
```

Raw and processed loan-level datasets are excluded from version control.

## Reproducing the existing experiments

The experiments were developed using Python 3.13.12. Other compatible environments may work but have not been verified to produce identical results.

### 1. Create the environment

From the repository root:

```bash
python -m venv .venv
```

Activate the environment:

- **Windows (Git Bash):** `source .venv/Scripts/activate`
- **Windows (PowerShell):** `.venv\Scripts\Activate.ps1`
- **macOS / Linux:** `source .venv/bin/activate`

Install the project and development dependencies:

```bash
python -m pip install -e ".[dev]"
```

### 2. Run quality checks

```bash
python -m ruff check src tests
python -m ruff format --check src tests
python -m pytest -q
```

Run the automated test suite with `python -m pytest -q`.

### 3. Prepare the historical dataset

Obtain the historical LendingClub accepted-loan dataset separately, following [data/README.md](data/README.md).

The Version 0.2 extraction uses:

`data/raw/accepted_2007_to_2018Q4.csv.gz`

Generate the expanded modeling cohort:

```bash
python -m credit_risk.extraction \
  --data data/raw/accepted_2007_to_2018Q4.csv.gz \
  --output data/processed/cohort_audit_v2.csv.gz \
  --chunksize 50000
```

The expected cohort contains 306,462 loans.

The expanded cohort used for the recorded experiments has SHA-256:

`c1582977a14cba40afb7205ce63cf29722ad8c1dfb4d13e2c9e0c2c1e507a2c0`

A matching checksum helps verify dataset consistency.

### 4. Run chronological validation

```bash
python -m credit_risk.experiment_runner
```

This fits the baseline and expanded model configurations on the 2012 training cohort and evaluates them on 2013 validation data.

Results are saved to:

`reports/validation_results.json`

This command is for 2013 development validation and model selection. It does not run the final 2014 evaluation.

### 5. Run probability calibration experiments

```bash
python -m credit_risk.calibration_experiment
```

This compares uncalibrated, sigmoid-calibrated, and isotonic-calibrated predictions using separate chronological model-fitting and calibration partitions.

Results are saved to:

`reports/calibration_results.json`

The 2014 test cohort is not evaluated by these experiment commands.

## Development direction

The approved Version 0.4 protocol uses expanded unweighted Logistic Regression, fit on 2012 and selected using 2013 validation. I ran this command once after freezing the protocol; it saved `reports/final_evaluation_results.json`. The 2014 holdout is evaluated and closed: I do not reuse it for model selection, threshold choice, calibration, or tuning.

```bash
python -m credit_risk.experiment_runner --final-test
```

Further research includes reviewing feature availability at origination and deciding whether interpretation or stability analyses are justified. The final 2014 evaluation and reporting are complete; the holdout remains closed to further model selection or tuning.

The intention is to keep the analysis reproducible while making the modeling assumptions and limitations explicit.

For details, see [Methodology and limitations](docs/methodology.md), [Project audit](docs/audit.md), and [Development roadmap](docs/next_steps.md).

## Use and limitations

This repository documents an experimental machine learning study. It is **not a validated credit underwriting system** and should not be used to make real lending decisions.

The models are trained on historical resolved loans, with incomplete verification of feature availability at the actual underwriting decision. The results should not be interpreted as prospective default-risk estimates.

## Author

**Khagendra Adhikari, PhD**

[GitHub](https://github.com/khagenA) · [LinkedIn](https://www.linkedin.com/in/khagendra-adhikari/)
