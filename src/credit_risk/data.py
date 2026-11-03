"""Conservative origination-feature dataset assembly.

Scope: resolved-loan historical classification, not prospective underwriting.
"""

from pathlib import Path

import pandas as pd

TARGET = "loan_status"
# Explicit allowlist: exclude all repayment / post-issue and identifying columns.
NUMERIC = [
    "loan_amnt",
    "annual_inc",
    "dti",
    "delinq_2yrs",
    "inq_last_6mths",
    "open_acc",
    "pub_rec",
    "revol_bal",
    "revol_util",
    "total_acc",
    "fico_range_low",
    "fico_range_high",
    "installment",
]
CATEGORICAL = [
    "term",
    "grade",
    "sub_grade",
    "emp_length",
    "home_ownership",
    "verification_status",
    "purpose",
    "application_type",
]
FEATURES = NUMERIC + CATEGORICAL
RESOLVED = {"Fully Paid": 0, "Charged Off": 1}


def load_resolved_loans(path: str | Path) -> tuple[pd.DataFrame, pd.Series, dict]:
    """Load allowed issue-time columns and resolved loans only.

    Excluding active loans leads to outcome-selection bias; this is a
    research baseline, NOT an estimate of prospectively observed default risk.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Data not found: {path}")
    header = pd.read_csv(path, nrows=0).columns
    required = FEATURES + [TARGET]
    missing = sorted(set(required).difference(header))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    df = pd.read_csv(path, usecols=required, low_memory=False)
    counts = {str(k): int(v) for k, v in df[TARGET].value_counts(dropna=False).items()}
    df = df[df[TARGET].isin(RESOLVED)].copy()
    if len(df) < 50 or df[TARGET].nunique() != 2:
        raise ValueError("Need >=50 resolved records containing both outcomes")
    for col in NUMERIC:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    # Remove missing-target rows through resolved-status filtering above.
    X = df[FEATURES].reset_index(drop=True)
    y = df[TARGET].map(RESOLVED).astype(int).reset_index(drop=True)
    metadata = {
        "source_rows_by_status": counts,
        "resolved_rows": len(df),
        "class_counts": {str(k): int(v) for k, v in y.value_counts().items()},
        "features": FEATURES,
        "target": "Charged Off vs Fully Paid",
    }
    return X, y, metadata
