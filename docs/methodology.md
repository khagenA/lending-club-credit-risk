# Methodology and limitations

## Research question

The current baseline asks whether loan attributes can distinguish historical LendingClub loans that were eventually marked **Charged Off** from loans marked **Fully Paid**, after restricting the sample to those two outcomes.

This is not the same as predicting default within 12 or 24 months of origination. A fixed-horizon predictor needs a stated information date, a defined outcome window, and rules for loans without enough observation time.

## Baseline pipeline

1. Load the original historical file and retain resolved outcomes.
2. Select candidate borrower and origination attributes from an explicit allowlist.
3. Stratify into training and test sets (80/20; random seed 42).
4. Fit imputation, scaling, and one-hot encoding on the training set.
5. Fit logistic regression and evaluate the untouched test set.
6. Save test metrics and a precision-recall plot.

## Reported metrics

The initial local experiment reported ROC-AUC **0.7324**, average precision **0.4112**, and Brier score **0.1410** on **21,427** test rows. These figures should be reproduced from the final committed environment and must not be interpreted as out-of-time performance.

## Known limitations

- The source used for the first baseline is a single 2015 Q4 subset.
- Restriction to resolved loans risks outcome-selection bias.
- The current feature allowlist is provisional pending timestamp verification.
- The random holdout does not estimate performance on future borrower populations.
- Fairness, calibration drift, robustness, and operational suitability are not established.

The expanded historical dataset will be assessed before choosing a prospective prediction problem and final evaluation design.
