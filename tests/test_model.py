import numpy as np
import pandas as pd

from credit_risk.data import CATEGORICAL, NUMERIC
from credit_risk.model import make_pipeline


def test_pipeline_handles_unseen_categories_and_missing_values():
    X = pd.DataFrame(
        {**{k: np.ones(60) for k in NUMERIC}, **{k: ["A"] * 60 for k in CATEGORICAL}}
    )
    X.loc[0, "dti"] = np.nan
    y = np.array([0, 1] * 30)
    model = make_pipeline().fit(X, y)
    novel = X.iloc[:2].copy()
    novel.loc[novel.index[0], "purpose"] = "new_category"
    prob = model.predict_proba(novel)
    assert prob.shape == (2, 2)
    assert np.isfinite(prob).all()
