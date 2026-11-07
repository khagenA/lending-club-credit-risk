"""Preprocessing pipelines for LendingClub credit-risk models."""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from credit_risk.features import (
    EXPANDED_CATEGORICAL_FEATURES,
    EXPANDED_NUMERIC_FEATURES,
)


def make_expanded_preprocessor() -> ColumnTransformer:
    """Create an unfitted preprocessing pipeline.

    Numerical features are imputed using training-set medians and
    scaled. Categorical features are imputed with a dedicated
    missing category and one-hot encoded.
    """
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="constant",
                    fill_value="Missing",
                ),
            ),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=True,
                ),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            (
                "numeric",
                numeric_pipeline,
                list(EXPANDED_NUMERIC_FEATURES),
            ),
            (
                "categorical",
                categorical_pipeline,
                list(EXPANDED_CATEGORICAL_FEATURES),
            ),
        ],
        remainder="drop",
    )


def prepare_categorical_missing_values(
    X: pd.DataFrame,
) -> pd.DataFrame:
    """Convert nullable categorical columns to object dtype with np.nan."""
    result = X.copy()

    for column in EXPANDED_CATEGORICAL_FEATURES:
        if column not in result.columns:
            raise ValueError(f"Missing categorical feature: {column}")

        result[column] = result[column].astype(object)
        result[column] = result[column].where(
            result[column].notna(),
            float("nan"),
        )

    return result


def make_expanded_pipeline_preprocessor() -> Pipeline:
    """Build an unfitted preprocessing pipeline for expanded features."""
    return Pipeline(
        steps=[
            (
                "categorical_conversion",
                FunctionTransformer(
                    prepare_categorical_missing_values,
                    validate=False,
                ),
            ),
            ("preprocessing", make_expanded_preprocessor()),
        ]
    )
