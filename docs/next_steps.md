# Review milestones (approval required for GitHub modifications)

## Completed
- Clean private working-copy structure (no GitHub changes)
- Leakage-related exclusion by positive feature allowlist
- Train-only preprocessing, untouched holdout
- Logistic-regression experiment and observed baseline metrics
- Four passing unit tests

## Next milestone — before calling the project portfolio ready
1. Inventory the original notebooks in detail; preserve credited EDA/plots and references.
2. Acquire a licensed, multi-vintage source with observation cutoff; define a 12- or 24-month
   horizon and appropriately label censored records.
3. Use chronological train/validation/test cohorts and compare to simple baselines.
4. Review feature timestamps, fairness risks, leakage risks, metadata, dataset privacy,
   and prohibited lending use cases.
5. Perform code review, full dependency install and GitHub CI tests across OSes.
6. Validate documentation, historical Git secrets, licensing, model cards, and provenance.
7. Only after these pass, consider inference service and deployment as a demonstration.
