"""Leakage-aware baseline pipeline, fit entirely on training data."""

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from credit_risk.preprocessing import make_expanded_pipeline_preprocessor

from .data import CATEGORICAL, NUMERIC


def make_pipeline() -> Pipeline:
    numeric = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("encode", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    prep = ColumnTransformer(
        [("numeric", numeric, NUMERIC), ("categorical", categorical, CATEGORICAL)]
    )
    return Pipeline(
        [
            ("preprocess", prep),
            ("classifier", LogisticRegression(max_iter=1500, solver="lbfgs")),
        ]
    )


def make_expanded_model() -> Pipeline:
    """Create an unfitted expanded-feature Logistic Regression model."""
    return Pipeline(
        steps=[
            ("features", make_expanded_pipeline_preprocessor()),
            (
                "classifier",
                LogisticRegression(
                    max_iter=2000,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )
