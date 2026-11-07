"""Tests for memory-efficient loan data profiling."""

import pandas as pd
import pytest

from credit_risk.profiling import profile_dataset


def test_profile_dataset_across_chunks(tmp_path):
    data = pd.DataFrame(
        {
            "issue_d": ["Dec-2015", "Jan-2016", "invalid"],
            "loan_status": [
                "Fully Paid",
                "Charged Off",
                "Current",
            ],
            "loan_amnt": [10000, 15000, -100],
            "last_pymnt_amnt": [100, None, 200],
        }
    )

    path = tmp_path / "sample.csv.gz"
    data.to_csv(path, index=False, compression="gzip")

    result = profile_dataset(path, chunksize=2)

    assert result["total_rows"] == 3
    assert result["total_columns"] == 4
    assert result["origination_year_counts"] == {
        "2015": 1,
        "2016": 1,
    }
    assert result["loan_status_counts"]["Fully Paid"] == 1
    assert result["loan_status_counts"]["Current"] == 1
    assert result["data_quality"]["missing_or_invalid_issue_dates"] == 1
    assert result["data_quality"]["missing_or_invalid_loan_amounts"] == 1
    assert result["missing_values_by_column"]["last_pymnt_amnt"] == 1
    assert "last_pymnt_amnt" in result["potential_leakage_columns"]


def test_profile_rejects_invalid_chunksize(tmp_path):
    with pytest.raises(ValueError, match="chunksize"):
        profile_dataset(tmp_path / "sample.csv", chunksize=0)


def test_profile_rejects_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        profile_dataset(tmp_path / "missing.csv")


def test_profile_rejects_empty_dataset(tmp_path):
    path = tmp_path / "empty.csv"
    path.write_text(
        "issue_d,loan_status,loan_amnt\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="no records"):
        profile_dataset(path)
