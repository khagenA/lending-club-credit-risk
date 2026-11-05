# Lending Club Credit Risk Prediction

**Python · Machine Learning · Credit Risk · Reproducible Analysis**

## Overview

This project revisits my first machine learning study: predicting repayment outcomes from historical LendingClub loans. I am rebuilding the analysis as a reproducible Python project, with a stronger emphasis on data leakage, model evaluation, and clear documentation.

The current baseline distinguishes loans marked **Fully Paid** from those marked **Charged Off**. This is a *retrospective, resolved-loan classification task*, not an estimate of default probability for all new applicants. The longer-term aim is to evaluate credit risk at a defined point in time using appropriately matured loan outcomes.

## Current scope

The initial dataset is a historical subset of loans issued in **October–December 2015**. The pipeline:

- Selects resolved loans and maps `Fully Paid` to 0 and `Charged Off` to 1.
- Uses a defined set of borrower and loan attributes rather than automatically including all available columns.
- Fits imputation, categorical encoding, and scaling inside a scikit-learn pipeline on training data only.
- Trains a logistic regression baseline and evaluates it on a stratified 20% holdout.
- Includes unit tests for input validation and preprocessing behavior.

The current random holdout is useful as a baseline but **does not measure performance on later lending vintages**. Filtering to resolved loans can introduce selection bias. The feature allowlist still needs a field-by-field audit for availability at loan origination.

## Baseline results

The following results were recorded in the initial local experiment on the 2015 Q4 subset and should be independently reproduced before being used for comparisons:

| Metric | Initial value |
|---|---:|
| Training examples | 85,708 |
| Test examples | 21,427 |
| Charged-off rate in test set | 19.97% |
| ROC-AUC | 0.7324 |
| Average precision | 0.4112 |
| Brier score | 0.1410 |

These figures are not prospective underwriting performance estimates. See [Methodology and limitations](docs/methodology.md).

## Technology

Python, pandas, NumPy, scikit-learn, Matplotlib, pytest, Ruff, and Git.

## Repository structure

```text
lending-club-credit-risk/
├── data/
│   └── README.md
├── docs/
│   ├── audit.md
│   ├── methodology.md
│   └── next_steps.md
├── src/credit_risk/
│   ├── data.py
│   ├── model.py
│   └── train.py
├── tests/
├── pyproject.toml
└── README.md
```

## Reproduce the baseline

Use **Python 3.10+**. From the repository root:

```bash
python -m venv .venv
```

Activate the environment:

- **Windows (Git Bash):** `source .venv/Scripts/activate`
- **Windows (PowerShell):** `.venv\Scripts\Activate.ps1`
- **macOS / Linux:** `source .venv/bin/activate`

Then install and test:

```bash
python -m pip install -e ".[dev]"
python -m pytest -v
python -m ruff check src tests
```

Obtain the historical CSV separately, as explained in [data/README.md](data/README.md). Run the baseline against the **original 2015 Q4 subset**:

```bash
python -m credit_risk.train --data data/raw/accepted_2007_to_2018Q4.csv
```

The script writes `metrics.json` and a precision-recall plot to `reports/latest/` by default. The run command above has not yet been verified on the expanded 2007–2018 dataset; that migration requires additional validation.

## Development direction

The next release expands coverage across historical LendingClub loan vintages, adds data provenance and schema checks, investigates outcome maturity, and designs a chronological evaluation. Model comparisons, interpretation, and a polished Kaggle notebook will follow after those foundations are verified.

For details, see [Project audit](docs/audit.md) and [Development roadmap](docs/next_steps.md).

## Use and limitations

This repository documents an experimental machine learning study. It is **not a validated credit underwriting system** and should not be used to make real lending decisions.

## Author

**Khagendra Adhikari, PhD**  
[GitHub](https://github.com/khagenA) · [LinkedIn](https://www.linkedin.com/in/khagendra-adhikari/)
