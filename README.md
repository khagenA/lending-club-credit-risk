# LendingClub Credit Risk — Reproducible Baseline (Work in Progress)

> Historical, resolved-loan classification. **Not** a validated live credit-decision system.

This project revisits an early LendingClub ML analysis with particular attention to
outcome leakage, honest evaluation, portable setup, and a maintainable Python package.
It compares loans labeled **Charged Off** with **Fully Paid**, conditioned on having
one of those final outcomes. This differs from estimating default at a fixed future horizon.

## Source and limitations

The originally supplied historical file contains **121,746 rows** and issues dated
October–December 2015, despite its broader archive filename. It does not support a
multi-year temporal holdout. We use a stratified 80/20 split for an explicitly
limited *in-distribution research baseline*; do not extrapolate to new vintages.
Excluded active loans introduce selection bias. The selected predictors use an
allowlist designed to avoid obvious repayment-related fields; their as-of-time
availability still needs external audit. Data rights require verification.

Read [design and limitations](docs/audit.md) and [data instructions](data/README.md).

## Setup (Windows / macOS / Linux)

Install Python 3.10+ and create a virtual environment:

```bash
python -m venv .venv
```

Activate it:

- macOS/Linux: `source .venv/bin/activate`
- Windows PowerShell: `.venv\\Scripts\\Activate.ps1`

```bash
python -m pip install -e '.[dev]'
python -m pytest -q
python -m credit_risk.train --data data/accepted_2007_to_2018Q4.csv
```

On Windows PowerShell, use `python -m pip install -e ".[dev]"` if needed.
Metrics and the precision–recall figure are written to the **ignored**
`reports/latest/` folder. The original CSV is not included in this archive.

## What the baseline demonstrates

- Explicit origination-variable allowlist, instead of dropping known bad columns
- Imputation and one-hot encoding fit only on training rows
- Logistic regression probability baseline
- Untouched stratified holdout: ROC-AUC, average precision, Brier score
- Unit tests for required columns, excluded leakage features, and unseen categories

## Remaining before public release

1. Validate a full multi-vintage data source, licensing, and borrower privacy.
2. Define a credible outcome horizon and evaluate chronological generalization.
3. Audit every selected predictor's availability at the prediction point.
4. Add EDA, baselines, error analysis, subgroup/fairness review, and a model card.
5. Review Git history for secrets and identify reusable original notebook work.
6. Add packaging lock/CI and optionally API/deployment after validation.

**This is a portfolio engineering foundation, not a production underwriting model.**

## Verified initial baseline (local run; 2026-11-02)

Tested with the supplied original 2015 Q4 CSV in a local environment using
pandas 2.2.3, scikit-learn 1.8.0, and matplotlib 3.10.8.

| Metric | Holdout value |
|---|---:|
| Training examples | 85,708 |
| Test examples | 21,427 |
| Charged-off prevalence (test) | 19.9748% |
| ROC-AUC | 0.732447 |
| Average precision | 0.411236 |
| Brier score | 0.141019 |

Four unit tests passed. These values are **not evidence of out-of-time
performance or production suitability**. Rerun before citing any result.

Package installation through the container's network was unavailable, so the
baseline was executed through `PYTHONPATH=src` with already installed libraries.
The project's editable-install command and hosted CI have **not** yet been verified.
