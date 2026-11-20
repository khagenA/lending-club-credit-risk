# LendingClub Credit Risk

## Project Overview and Objective

I studied whether information about a borrower and loan can distinguish historical LendingClub loans that were **Fully Paid** from those that were **Charged Off**.

This is a retrospective classification study of loans with resolved outcomes. It does not estimate default risk for all new applicants or establish how a model would perform in a lending decision.

## Dataset

I used LendingClub accepted-loan records from a Kaggle mirror. The study cohort includes 36-month loans issued from 2012 through 2014 whose final status is Fully Paid or Charged Off. It contains 306,462 loans. The source, attribution, and licensing caveats are documented in [data/README.md](data/README.md).

## Methodology

I prepared and checked the cohort, then used an explicit allowlist of borrower and loan features to reduce the risk of using outcome or repayment information. Numerical and categorical preprocessing is fitted on training observations only. The final candidate is expanded, unweighted Logistic Regression using 16 features.

I split the data by origination year: 2012 for model fitting, 2013 for validation and model selection, and 2014 for one final out-of-time evaluation after the protocol was frozen. Chronological splitting better reflects evaluation on loans from a later period than a random split would. The 2014 cohort was not used to choose the model, features, threshold, or calibration method.

## Results

The final model was fitted on 43,470 loans from 2012 and evaluated once on 162,570 loans from 2014.

| 2014 metric | Result | What it tells us |
|---|---:|---|
| Average Precision | **0.2105** | Summarizes how well the model finds charged-off loans while limiting false alarms. |
| ROC-AUC | **0.6439** | How often a charged-off loan scores above a fully paid loan. |
| Brier score | **0.1150** | Average squared difference between predicted probabilities and actual outcomes. Lower is better. |

For context, the selected model scored Average Precision 0.1943, ROC-AUC 0.6465, and Brier score 0.1053 on the 2013 validation cohort. Charged-off prevalence rose from 12.33% in 2013 to 13.73% in 2014. Because prevalence can affect Average Precision and Brier score, their changes alone do not establish a change in ranking or probability calibration. ROC-AUC was nearly unchanged.

## Key Findings and Conclusion

The model shows **moderate ability to distinguish historical fully repaid loans from charged-off loans** in a later cohort. Its ranking performance was similar in 2013 and 2014, but probability accuracy was weaker on 2014 by Brier score. These results describe resolved historical loans only. They do not establish prospective default prediction or support production lending decisions.

## Limitations

- Restricting analysis to loans with resolved outcomes can create selection bias; observed outcomes may not represent all originated loans.
- Borrowers, lending conditions, and the cohort can change over time.
- I have not fully verified that every selected feature was available at the actual underwriting decision.
- The target is eventual loan outcome, not default within a defined prediction horizon.

## Reproducing the Project

The project requires Python 3.10 or later and was verified with Python 3.13.12. From the repository root, create an environment:

```text
python -m venv .venv
```

Activate it using the command for your shell:

**Windows PowerShell**

```powershell
.\.venv\Scripts\Activate.ps1
```

**Windows Git Bash**

```bash
source .venv/Scripts/activate
```

**macOS/Linux**

```bash
source .venv/bin/activate
```

Install the project and development tools:

```text
python -m pip install -e ".[dev]"
```

The runtime and development package requirements are listed in `pyproject.toml`. Download the historical dataset separately as described in [data/README.md](data/README.md), and place it at `data/raw/accepted_2007_to_2018Q4.csv.gz`. Then run the routine cohort preparation, 2013 experiments, and quality checks:

```bash
python -m credit_risk.extraction --data data/raw/accepted_2007_to_2018Q4.csv.gz --output data/processed/cohort_audit_v2.csv.gz --chunksize 50000
python -m credit_risk.experiment_runner
python -m credit_risk.calibration_experiment
python -m ruff check src tests
python -m ruff format --check src tests
python -m pytest -q
```

The extraction expects the historical source file; the experiments use the generated cohort. The validation and calibration commands evaluate 2013 and do not run the 2014 evaluation. The 2014 evaluation was a one-time run after protocol freeze; its recorded results are in `reports/final_evaluation_results.json`. Do not rerun it as part of routine reproduction.

## Repository Guide

- `notebooks/01_exploratory_analysis.ipynb` — v0.3 exploratory analysis.
- `src/credit_risk/` — cohort preparation, features, preprocessing, modeling, and evaluation.
- `reports/` — aggregate profiles and recorded validation, calibration, and final evaluation results.
- `tests/` — automated checks for data handling and modeling components.
- `docs/methodology.md` — detailed methods and scientific decisions.
- `docs/audit.md` — project history and quality review.
- `docs/next_steps.md` — completed milestones and future work.

## Author

**Khagendra Adhikari, PhD**

[GitHub](https://github.com/khagenA) · [LinkedIn](https://www.linkedin.com/in/khagendra-adhikari/)
