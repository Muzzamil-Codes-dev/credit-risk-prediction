"""Preprocessing pipeline built with ColumnTransformer.

The preprocessor is always used INSIDE a model Pipeline, so every statistic
(medians, modes, means/stds, category lists) is fitted on the training folds
only. That is the core defence against data leakage.
"""

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from src.features import (
    CATEGORICAL_FEATURES,
    GRADE_ORDER,
    NUMERIC_FEATURES,
    ORDINAL_FEATURES,
)


def build_preprocessor() -> ColumnTransformer:
    """Numeric: median impute + scale. Nominal: mode impute + one-hot.
    Ordinal (loan_grade): encoded A->0 ... G->6 to keep its ranking."""

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    ordinal_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "ordinal",
                OrdinalEncoder(
                    categories=[GRADE_ORDER],
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
            ("ord", ordinal_pipeline, ORDINAL_FEATURES),
        ]
    )


def get_feature_names(preprocessor: ColumnTransformer) -> list[str]:
    """Human-readable feature names after transformation (for importances/SHAP)."""
    names = preprocessor.get_feature_names_out()
    # Strip the "num__" / "cat__" / "ord__" prefixes for cleaner plots
    return [n.split("__", 1)[-1] for n in names]
