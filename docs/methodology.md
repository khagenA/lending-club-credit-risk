# Methodology and limitations

## Research question

This project examines whether borrower and loan attributes can distinguish historical LendingClub loans eventually marked **Charged Off** from loans marked **Fully Paid**.

The outcome is binary:

- `0` — Fully Paid
- `1` — Charged Off

This is a retrospective classification study. It is not a fixed-horizon default prediction model, and its estimates should not be interpreted as prospective underwriting probabilities.

## Initial baseline (v0.1)

The first experiment used a single 2015 Q4 subset and an 80/20 stratified random train/test split with random seed 42.

The pipeline included feature selection, imputation, scaling, categorical encoding, and Logistic Regression.

The initial local experiment reported:

| Metric | Result |
|---|---:|
| ROC-AUC | 0.7324 |
| Average precision | 0.4112 |
| Brier score | 0.1410 |
| Test observations | 21,427 |

These historical results require reproduction from the final committed environment.

Because this experiment used a different dataset and random splitting, its metrics are **not directly comparable** with the chronological Version 0.2 results.

## Expanded historical cohort (v0.2)

The Version 0.2 analysis uses the historical LendingClub accepted-loan dataset covering 2007–2018.

The selected modeling cohort contains loans meeting the following criteria:

- Issued between 2012 and 2014
- 36-month loan term
- Final status of Fully Paid or Charged Off

Loans with unresolved or other statuses are excluded.

The resulting cohort contains **306,462 loans**, including **40,596 charged-off loans**.

### Outcome-selection limitation

Restricting the dataset to resolved outcomes can introduce selection bias. The resulting observed charged-off rates do not necessarily represent the default rate of all loans originated during those years.

The target represents eventual loan outcome rather than charge-off within a fixed observation window.

## Feature selection

Version 0.2 uses two feature sets.

### Engineered baseline: 6 features

- `loan_amnt`
- `annual_inc`
- `dti`
- `fico_range_low`
- `fico_range_high`
- `credit_history_months`

### Expanded model: 16 features

The expanded feature set includes all six baseline features plus:

**Numerical**

- `revol_util`
- `revol_bal`
- `open_acc`
- `total_acc`
- `delinq_2yrs`
- `inq_last_6mths`
- `pub_rec`

**Categorical**

- `emp_length`
- `home_ownership`
- `purpose`

An explicit allowlist limits model inputs to approved features. Lender-assigned grades, interest rates, repayment information, recoveries, loan status, and target labels are excluded from the predictor matrix.

### Feature timing and leakage

The intended reference point is loan origination.

Most selected fields describe borrower, loan, or credit characteristics associated with origination. However, the exact availability of every feature at the initial underwriting decision has not been independently verified.

`credit_history_months` measures the calendar-month difference between `earliest_cr_line` and `issue_d`. It describes credit-history age at loan issuance, not necessarily at application submission.

Excluding obvious post-origination columns reduces leakage risk but does not establish that every remaining predictor is free of timing-related leakage.

## Preprocessing and data quality

The expanded cohort has two features with missing values:

| Feature | Missing values |
|---|---:|
| `revol_util` | 174 |
| `emp_length` | 16,370 |

Other selected features have no missing values in the extracted cohort.

The preprocessing pipeline uses:

- Strict numeric conversion for approved numeric predictors
- Median imputation and standardization for numerical features
- A dedicated missing category for categorical features
- One-hot encoding with support for unseen categories

Preprocessing parameters are fitted only on model-training observations.

## Chronological model validation

Version 0.2 replaces the original random-split evaluation with chronological partitions.

| Partition | Origination year | Records |
|---|---|---:|
| Training | 2012 | 43,470 |
| Validation | 2013 | 100,422 |
| Held-out test | 2014 | 162,570 |

Four Logistic Regression configurations were evaluated: baseline and expanded features, each with unweighted and balanced class weights.

The best-performing configuration among these four on 2013 validation data was expanded, unweighted Logistic Regression.

| Validation metric | Result |
|---|---:|
| ROC-AUC | 0.6465 |
| Average precision | 0.1943 |
| Brier score | 0.1053 |
| Overall calibration bias | +1.63 percentage points |

These 2013 results informed model selection; they are not an independent final performance estimate. The frozen 2014 out-of-time results are reported below.

## Probability calibration experiment

A separate experiment evaluates whether probability calibration improves the expanded, unweighted model.

The 2012 cohort is divided chronologically:

| Partition | Period | Records |
|---|---|---:|
| Model fitting | January–August 2012 | 23,209 |
| Calibration fitting | September–December 2012 | 20,261 |
| Validation | 2013 | 100,422 |

The fitted classifier remains frozen while sigmoid and isotonic calibrators are fitted using the later 2012 observations.

The calibration experiment produced:

| Method | ROC-AUC | Brier score | Overall bias |
|---|---:|---:|---:|
| Uncalibrated | 0.6412 | 0.1063 | +2.90 pp |
| Sigmoid | 0.6412 | 0.1053 | +0.69 pp |
| Isotonic | 0.6404 | 0.1054 | +0.69 pp |

Sigmoid calibration achieved the best Brier score and mean calibration-bin gap among these three alternatives.

This experiment uses fewer classifier-training observations than the primary Version 0.2 comparison. Therefore, these results do not establish that a calibrated model improves on the full-year 2012 uncalibrated model. Calibration remains supporting research and is excluded from the Version 0.4 final candidate.

## Version 0.4 final model-selection and evaluation protocol

I use the existing resolved-loan cohort and chronological partitions: 2012 for model fitting, 2013 exclusively for development validation and model selection, and 2014 for one reserved out-of-time evaluation after the protocol is frozen.

The selected candidate is **expanded, unweighted Logistic Regression**. In the recorded 2013 comparison, it had the strongest Average Precision (0.1943) among the four tested configurations. Average Precision is the primary selection metric because Charged Off is the less frequent class. ROC-AUC, Brier score, overall calibration bias, and mean and maximum absolute calibration gaps across 10 equal-frequency bins are secondary diagnostics. The recorded validation values are model-selection evidence, not an independent performance estimate.

I fit the model and all learned preprocessing on all 2012 training records. The feature allowlist is the existing 16 expanded features: `loan_amnt`, `annual_inc`, `dti`, `fico_range_low`, `fico_range_high`, `credit_history_months`, `revol_util`, `revol_bal`, `open_acc`, `total_acc`, `delinq_2yrs`, `inq_last_6mths`, `pub_rec`, `emp_length`, `home_ownership`, and `purpose`. Numeric features use training-set median imputation and standard scaling. Categorical features use a dedicated missing category and one-hot encoding with unknown categories ignored.

The classifier uses the existing `expanded_unweighted` configuration: scikit-learn Logistic Regression with `max_iter=2000`, `class_weight=None`, and `random_state=42` (default solver). I do not calibrate the final candidate, optimize a classification threshold, or fit on 2013. I report probability-based metrics and calibration diagnostics.

I evaluated the frozen 2012 model once on 2014. The result remains an estimate for resolved loans in this historical cohort, with potential outcome-selection bias, temporal shift, and incomplete verification of feature availability at underwriting. It is not prospective default risk for all originated loans.

## Version 0.4 final out-of-time results

I evaluated the frozen expanded, unweighted Logistic Regression once on the 2014 test cohort. The model was trained on 43,470 loans from 2012; the test cohort contains 162,570 loans. The charged-off prevalence was 12.33% in 2013 validation and 13.73% in the 2014 test cohort.

| Metric | 2013 validation | 2014 out-of-time |
|---|---:|---:|
| Average Precision | 0.1943 | 0.2105 |
| ROC-AUC | 0.6465 | 0.6439 |
| Brier score | 0.1053 | 0.1150 |
| Overall calibration bias | +1.63 pp | +0.76 pp |
| Mean absolute calibration-bin gap | 1.63 pp | 0.88 pp |
| Maximum absolute calibration-bin gap | 2.80 pp | 2.47 pp |

Average Precision increased on the 2014 cohort, whose charged-off prevalence was higher. Since Average Precision depends on class prevalence, I do not treat this change by itself as evidence of better discrimination. ROC-AUC was nearly unchanged, indicating similar ranking discrimination across the two cohorts. The higher 2014 Brier score indicates worse overall probability accuracy. Calibration bias and equal-frequency-bin gaps were smaller in 2014, so the calibration diagnostics do not move in lockstep with the Brier score.

Both evaluations cover only loans with resolved outcomes. The 2014 metrics therefore remain subject to outcome-selection bias and historical cohort shifts. Feature availability at the actual underwriting point is also not fully verified. I do not interpret these results as prospective default-risk estimates.
