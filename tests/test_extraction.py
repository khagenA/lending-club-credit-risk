"""Tests for historical cohort extraction."""

import pandas as pd
import pytest

from credit_risk.extraction import AUDIT_COLUMNS, extract_audit_cohort


def test_extract_audit_cohort(tmp_path):
    source = tmp_path / "loans.csv"
    output = tmp_path / "cohort.csv.gz"

    records = pd.DataFrame(
        {
            "id": ["1", "2", "3"],
            "issue_d": ["Jan-2012", "Jun-2013", "Jan-2018"],
            "term": ["36 months"] * 3,
            "loan_status": [
                "Fully Paid",
                "Charged Off",
                "Current",
            ],
            "loan_amnt": [10000, 12000, 15000],
            "grade": ["A", "B", "C"],
            "sub_grade": ["A1", "B2", "C3"],
            "int_rate": [8.5, 12.5, 16.5],
            "annual_inc": [60000, 50000, 40000],
            "dti": [12.0, 18.0, 25.0],
            "fico_range_low": [700, 680, 660],
            "fico_range_high": [704, 684, 664],
            "earliest_cr_line": [
                "Jan-2000",
                "Jan-2001",
                "Jan-2002",
            ],
            "last_pymnt_d": ["Jan-2015", "Jan-2016", None],
            "last_pymnt_amnt": [200, 100, 0],
            "recoveries": [0, 1000, 0],
        }
    )
    from credit_risk.extraction import AUDIT_COLUMNS

    for column in AUDIT_COLUMNS:
        if column not in records.columns:
            records[column] = None

    records.to_csv(source, index=False)

    result = extract_audit_cohort(
        source,
        output,
        chunksize=2,
    )

    extracted = pd.read_csv(output, dtype={"id": "string"})

    assert result["total_rows"] == 2
    assert extracted["id"].tolist() == ["1", "2"]
    assert extracted["split"].tolist() == [
        "train",
        "validation",
    ]


def test_extract_rejects_overwrite(tmp_path):
    source = tmp_path / "loans.csv"
    output = tmp_path / "cohort.csv.gz"

    source.write_text("test", encoding="utf-8")
    output.write_text("existing", encoding="utf-8")

    with pytest.raises(FileExistsError):
        extract_audit_cohort(source, output)


def test_extraction_cleans_up_when_no_loans_match(tmp_path):
    source = tmp_path / "loans.csv"
    output = tmp_path / "cohort.csv.gz"

    records = pd.DataFrame({column: [None] for column in AUDIT_COLUMNS})

    records["id"] = "1"
    records["issue_d"] = "Jan-2018"
    records["term"] = "36 months"
    records["loan_status"] = "Current"

    records.to_csv(source, index=False)

    with pytest.raises(ValueError, match="No loans matched"):
        extract_audit_cohort(source, output, chunksize=1)

    assert not output.exists()
    assert list(tmp_path.glob(".cohort_*.csv.gz")) == []
