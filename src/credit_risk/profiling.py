"""Memory-efficient profiling of historical LendingClub loan data."""

import argparse
import json
from collections import Counter
from pathlib import Path

import pandas as pd

from credit_risk.validation import validate_chunk

POTENTIAL_LEAKAGE_FIELDS = {
    "last_pymnt_amnt",
    "last_pymnt_d",
    "next_pymnt_d",
    "total_pymnt",
    "total_pymnt_inv",
    "total_rec_prncp",
    "total_rec_int",
    "total_rec_late_fee",
    "recoveries",
    "collection_recovery_fee",
    "out_prncp",
    "out_prncp_inv",
    "last_credit_pull_d",
}


def profile_dataset(
    path: str | Path,
    chunksize: int = 50_000,
) -> dict:
    """Profile a CSV in chunks without retaining individual loan records."""
    if chunksize <= 0:
        raise ValueError("chunksize must be positive")

    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(path)

    total_rows = 0
    missing_counts = Counter()
    status_counts = Counter()
    year_counts = Counter()
    unknown_statuses = set()

    invalid_dates = 0
    missing_statuses = 0
    invalid_amounts = 0
    columns = None

    reader = pd.read_csv(
        path,
        compression="infer",
        chunksize=chunksize,
        low_memory=False,
    )

    for chunk in reader:
        current_columns = list(chunk.columns)

        if columns is None:
            columns = current_columns
        elif current_columns != columns:
            raise ValueError("Dataset schema changed between chunks")

        quality = validate_chunk(chunk)
        total_rows += quality["rows"]

        invalid_dates += quality["missing_issue_dates"]
        missing_statuses += quality["missing_loan_status"]
        invalid_amounts += quality["invalid_loan_amounts"]

        unknown_statuses.update(quality["unknown_loan_statuses"])

        missing_counts.update(
            {name: int(count) for name, count in chunk.isna().sum().items()}
        )

        statuses = chunk["loan_status"].fillna("<MISSING>")
        statuses = statuses.astype(str).str.strip()

        status_counts.update(
            {str(name): int(count) for name, count in statuses.value_counts().items()}
        )

        dates = pd.to_datetime(
            chunk["issue_d"],
            format="%b-%Y",
            errors="coerce",
        )

        valid_years = dates.dt.year.dropna().astype(int)

        year_counts.update(
            {
                str(year): int(count)
                for year, count in valid_years.value_counts().items()
            }
        )

    if total_rows == 0:
        raise ValueError("Dataset contains no records")

    return {
        "source_filename": path.name,
        "total_rows": total_rows,
        "total_columns": len(columns),
        "origination_year_counts": dict(sorted(year_counts.items())),
        "loan_status_counts": dict(sorted(status_counts.items())),
        "data_quality": {
            "missing_or_invalid_issue_dates": invalid_dates,
            "missing_loan_statuses": missing_statuses,
            "missing_or_invalid_loan_amounts": invalid_amounts,
            "unknown_statuses": sorted(unknown_statuses),
        },
        "missing_values_by_column": dict(sorted(missing_counts.items())),
        "potential_leakage_columns": sorted(
            POTENTIAL_LEAKAGE_FIELDS.intersection(columns)
        ),
    }


def main() -> None:
    """Run dataset profiling from the command line."""
    parser = argparse.ArgumentParser(description="Profile LendingClub loan data.")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/data_profile.json"),
    )
    parser.add_argument("--chunksize", type=int, default=50_000)

    args = parser.parse_args()

    profile = profile_dataset(args.data, args.chunksize)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(profile, indent=2),
        encoding="utf-8",
    )

    print(f"Records: {profile['total_rows']:,}")
    print(f"Columns: {profile['total_columns']}")
    print(f"Report saved: {args.output}")


if __name__ == "__main__":
    main()
