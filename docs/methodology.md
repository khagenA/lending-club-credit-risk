# Methodology and limitations

This document records the study design and decisions behind the reported results. The project is retrospective classification of resolved loans, not a prospective default model.

## Research question and target

I ask whether borrower and loan attributes can distinguish loans eventually marked **Charged Off** from those marked **Fully Paid**.

- `0` — Fully Paid
- `1` — Charged Off

The target is eventual loan status in the historical data snapshot. It is not charge-off within a fixed prediction horizon. Loans with unresolved or other statuses are excluded, which can bias the observed outcome distribution.

## Cohort and chronological partitions

The source is the historical accepted-loan dataset covering 2007–2018. I select 36-month loans issued from 2012 through 2014 with resolved outcomes. The cohort has 306,462 records. Cohort rules are implemented in the existing extraction pipeline and are retained across the experiments. See [data/README.md](../data/README.md) for provenance and licensing caveats.

The previously reported count of 40,596 charged-off loans is not established by the checked-in aggregate reports, which provide the source profile and partition sizes but not the charged-off count for this filtered cohort. I have omitted that count pending verification against the cohort data.

| Role | Origination year | Records | Use |
|---|---:|---:|---|
| Training | 2012 | 43,470 | Fit the model and learned preprocessing. |
| Validation | 2013 | 100,422 | Compare candidates and select the final configuration. |
| Out-of-time test | 2014 | 162,570 | One final evaluation after the protocol was frozen. |

Using later years for validation and testing provides a check on performance across time. I did not use the 2014 cohort to select features, model settings, a threshold, or a calibration method. It is closed to further model selection and tuning.

## Features and preprocessing

The baseline uses six numerical features: `loan_amnt`, `annual_inc`, `dti`, `fico_range_low`, `fico_range_high`, and `credit_history_months`.

The expanded model adds seven numerical features (`revol_util`, `revol_bal`, `open_acc`, `total_acc`, `delinq_2yrs`, `inq_last_6mths`, and `pub_rec`) and three categorical features (`emp_length`, `home_ownership`, and `purpose`). The allowlist excludes loan status, target labels, lender-assigned grades, interest rates, recoveries, and repayment information.

The baseline uses standard scaling and requires complete numerical predictors. The expanded model uses median imputation and standard scaling for numerical columns, plus a dedicated missing category and one-hot encoding for categorical columns. I fit these steps on the relevant training data and ignore unseen categories during transformation. The engineered credit-history feature requires valid dates.

The feature list is intended to represent borrower and loan information near origination. I have not independently confirmed when every field became available during underwriting. `credit_history_months` is calculated from `earliest_cr_line` to `issue_d`, so it measures credit history at loan issuance, not necessarily at application.

## Model selection and final candidate

I compared baseline and expanded Logistic Regression with unweighted and class-balanced settings on 2013 validation data. Average Precision was the primary selection metric because Charged Off is the less frequent outcome. The expanded, unweighted configuration had the highest validation Average Precision (0.1943) among the four configurations. ROC-AUC, Brier score, and calibration diagnostics were secondary measures.

The final candidate is expanded, unweighted Logistic Regression, fitted on all 43,470 training records from 2012. Its settings include `max_iter=2000`, `random_state=42`, and the `lbfgs` solver. I used the model's uncalibrated probabilities and performed no threshold optimization. The separate sigmoid and isotonic experiments use a smaller model-fitting sample.

For those calibration experiments, the classifier was fitted on January–August 2012 (23,209 records), calibrated on September–December 2012 (20,261), and evaluated on 2013. Brier scores were 0.1063 without calibration, 0.1053 with sigmoid calibration, and 0.1054 with isotonic calibration. Since this experiment used fewer model-fitting records than the final candidate, it does not establish that calibration would improve the full-year model.

## Metrics and results

Average Precision summarizes how well the model retrieves charged-off loans, with the less frequent class in view. ROC-AUC measures ranking: the chance that a charged-off loan receives a higher score than a fully paid loan. Brier score measures probability error, with lower values indicating better probability accuracy. Calibration bias and bin gaps compare predicted probabilities with observed outcome rates; they are diagnostics, not guarantees of future calibration.

Calibration bias is the mean predicted charge-off probability minus the observed charge-off rate. A positive value means the model predicts a higher average charge-off probability than the observed rate. I report bias in percentage points (pp).

| Metric | 2013 validation | 2014 out-of-time |
|---|---:|---:|
| Charged-off prevalence | 12.33% | 13.73% |
| Average Precision | 0.1943 | 0.2105 |
| ROC-AUC | 0.6465 | 0.6439 |
| Brier score | 0.1053 | 0.1150 |
| Overall calibration bias | +1.63 pp | +0.76 pp |
| Mean absolute calibration-bin gap | 1.63 pp | 0.88 pp |
| Maximum absolute calibration-bin gap | 2.80 pp | 2.47 pp |

Charged-off prevalence rose from 12.33% in 2013 to 13.73% in 2014. Because prevalence can affect Average Precision and Brier score, their changes alone do not establish a change in ranking or probability calibration. ROC-AUC is nearly unchanged. The higher Brier score reflects greater average probability error on the 2014 cohort, but does not by itself show that calibration worsened.

## Limitations

The results apply to historical loans with resolved outcomes. Outcome-selection bias, changes in borrower populations and lending conditions, and incomplete verification of feature timing limit generalization. I split by origination date using eventual outcomes from a later snapshot. The split therefore does not establish that the 2012 labels would have been available when the 2013 loans were issued. The study does not establish performance for unresolved loans, new applicants, or future periods. It has not established fairness, operational suitability, or production readiness. These findings are not prospective default-risk estimates and should not guide real lending decisions.
