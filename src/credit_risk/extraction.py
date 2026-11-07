"""Extract historical loan cohorts using bounded memory."""

import argparse
import gzip
import os
import tempfile
from pathlib import Path

import pandas as pd

from credit_risk.cohort import (
    assign_temporal_split,
    select_modeling_cohort,
)

AUDIT_COLUMNS = [
    # Loan identity and cohort selection
    "id",
    "issue_d",
    "term",
    "loan_status",
    # Loan characteristics
    "loan_amnt",
    # Borrower financial information
    "annual_inc",
    "dti",
    "emp_length",
    "home_ownership",
    "purpose",
    # Credit bureau information
    "fico_range_low",
    "fico_range_high",
    "earliest_cr_line",
    "revol_util",
    "revol_bal",
    "open_acc",
    "total_acc",
    "delinq_2yrs",
    "inq_last_6mths",
    "pub_rec",
    # Lender-generated information for auditing only
    "grade",
    "sub_grade",
    "int_rate",
    "verification_status",
    "application_type",
    # Post-origination information for leakage auditing only
    "last_pymnt_d",
    "last_pymnt_amnt",
    "recoveries",
]


def extract_audit_cohort(
    source: str | Path,
    destination: str | Path,
    chunksize: int = 50_000,
) -> dict:
    """Extract a historical audit cohort with safe output handling."""
    if chunksize <= 0:
        raise ValueError("chunksize must be positive")

    source = Path(source)
    destination = Path(destination)

    if source.resolve() == destination.resolve():
        raise ValueError("Source and destination must be different")

    if not source.is_file():
        raise FileNotFoundError(source)

    if destination.exists():
        raise FileExistsError(f"Destination already exists: {destination}")

    header = pd.read_csv(source, nrows=0).columns
    missing = set(AUDIT_COLUMNS) - set(header)

    if missing:
        raise ValueError(f"Missing audit columns: {sorted(missing)}")

    destination.parent.mkdir(parents=True, exist_ok=True)

    counts = {"train": 0, "validation": 0, "test": 0}
    seen_ids = set()
    written = False

    fd, temporary_name = tempfile.mkstemp(
        prefix=".cohort_",
        suffix=".csv.gz",
        dir=destination.parent,
    )
    os.close(fd)
    temporary_path = Path(temporary_name)

    try:
        with gzip.open(
            temporary_path,
            mode="wt",
            encoding="utf-8",
            newline="",
        ) as output:
            for chunk in pd.read_csv(
                source,
                usecols=AUDIT_COLUMNS,
                chunksize=chunksize,
                low_memory=False,
                dtype={"id": "string"},
            ):
                selected = select_modeling_cohort(chunk)

                if selected.empty:
                    continue

                selected = assign_temporal_split(selected)

                ids = selected["id"].astype("string")
                missing_ids = ids.isna() | ids.str.strip().eq("").fillna(False)

                if missing_ids.any():
                    raise ValueError("Missing loan IDs in selected cohort")

                current_ids = ids.tolist()

                if len(current_ids) != len(set(current_ids)):
                    raise ValueError("Duplicate loan IDs within a chunk")

                if seen_ids.intersection(current_ids):
                    raise ValueError("Duplicate loan IDs across chunks")

                seen_ids.update(current_ids)

                for name, count in selected["split"].value_counts().items():
                    counts[name] += int(count)

                selected.to_csv(
                    output,
                    index=False,
                    header=not written,
                )
                written = True

        if not written:
            raise ValueError("No loans matched the cohort criteria")

        if sum(counts.values()) != len(seen_ids):
            raise ValueError("Extracted record count does not match unique IDs")

        if destination.exists():
            raise FileExistsError(
                f"Destination created during extraction: {destination}"
            )

        temporary_path.rename(destination)

    finally:
        temporary_path.unlink(missing_ok=True)

    return {
        "destination": str(destination),
        "total_rows": sum(counts.values()),
        "split_counts": counts,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract historical LendingClub audit cohorts."
    )
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--chunksize", type=int, default=50_000)

    args = parser.parse_args()

    result = extract_audit_cohort(
        args.data,
        args.output,
        args.chunksize,
    )

    print(f"Extracted {result['total_rows']:,} records")
    print(f"Split counts: {result['split_counts']}")
    print(f"Saved to: {result['destination']}")


if __name__ == "__main__":
    main()
