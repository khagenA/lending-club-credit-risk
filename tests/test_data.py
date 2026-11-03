import pandas as pd
import pytest

from credit_risk.data import CATEGORICAL, FEATURES, NUMERIC, load_resolved_loans


def test_allowlist_excludes_outcome_features():
    assert "last_pymnt_amnt" not in FEATURES
    assert "out_prncp" not in FEATURES
    assert "total_pymnt" not in FEATURES
    assert "loan_status" not in FEATURES


def test_loader_filters_unresolved_and_disallows_outcome_features(tmp_path):
    rows = []
    for i in range(80):
        row = {k: 3.0 for k in NUMERIC}
        row.update({k: "example" for k in CATEGORICAL})
        row["loan_status"] = ["Fully Paid", "Charged Off", "Current"][i % 3]
        row["last_pymnt_amnt"] = 10000
        rows.append(row)
    p = tmp_path / "toy.csv"
    pd.DataFrame(rows).to_csv(p, index=False)
    X, y, meta = load_resolved_loans(p)
    assert len(X) == 54
    assert set(y) == {0, 1}
    assert list(X.columns) == FEATURES
    assert "last_pymnt_amnt" not in X.columns
    assert meta["resolved_rows"] == 54


def test_missing_columns_fail(tmp_path):
    p = tmp_path / "bad.csv"
    pd.DataFrame({"loan_status": ["Fully Paid"]}).to_csv(p, index=False)
    with pytest.raises(ValueError, match="Missing required"):
        load_resolved_loans(p)
