# Initial audit and design decisions

- Public original included 3 notebooks, a raw CSV, processed CSV and dictionary.
- The raw archive is a 2015 Q4 slice, NOT a complete multi-year dataset.
- The original processed CSV retained `last_pymnt_amnt`, a future outcome-related field.
- Original notebook evaluation reused test data for neural-network validation.
- This baseline uses an explicit allowlist and a single untouched stratified test split.
- Split is random, **not time-aware**. Do not describe its metrics as an out-of-time result.
- Current task is **charged off vs fully paid conditional on resolved status**.
- A fixed-horizon origination-time underwriting predictor requires a more complete
  multi-vintage dataset with outcome observation dates and defensible censoring.
- No metrics or claims from alternative project drafts are imported.
- A feature-by-feature as-of-time audit, fairness review, licensing verification,
  security/history scan, and model-card documentation are needed prior to any publication.
- An API, model registry, and Docker are intentionally deferred until the baseline
  is scientifically validated. Adding an endpoint alone does not make it production ready.
