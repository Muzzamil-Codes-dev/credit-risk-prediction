"""Feature engineering and feature-group definitions.

Every transformation here is a fixed, row-wise rule (no statistics learned
from the data), so it is safe to apply *before* the train-test split without
causing leakage. Anything that needs fitting (imputers, scalers, encoders)
belongs in src/preprocessing.py instead.
"""

import numpy as np
import pandas as pd

# loan_grade is ordered (A = best credit grade, G = worst)
GRADE_ORDER = ["A", "B", "C", "D", "E", "F", "G"]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create model-ready engineered features.

    - Missing-value flags: *why* a value is missing can itself predict risk
      (e.g. no employment length reported). Flags are created BEFORE any
      imputation so the information is not lost.
    - credit_hist_start_age: age minus credit history length, i.e. how old the
      person was when they first obtained credit. Younger starts can indicate
      longer, more established borrowing records.
    - person_income_log: income is heavily right-skewed; log1p makes it far
      better behaved for linear models, KNN and SVM.
    """
    df = df.copy()

    df["emp_length_missing"] = df["person_emp_length"].isna().astype(int)
    df["int_rate_missing"] = df["loan_int_rate"].isna().astype(int)
    df["credit_hist_start_age"] = df["person_age"] - df["cb_person_cred_hist_length"]
    df["person_income_log"] = np.log1p(df["person_income"])

    return df


# ---- Feature groups used by the ColumnTransformer -------------------------
# Numeric features: median-imputed then standard-scaled
NUMERIC_FEATURES = [
    "person_age",
    "person_income_log",
    "person_emp_length",
    "loan_amnt",
    "loan_int_rate",
    "loan_percent_income",
    "cb_person_cred_hist_length",
    "credit_hist_start_age",
    "emp_length_missing",
    "int_rate_missing",
]

# Nominal categoricals: one-hot encoded (no natural order)
CATEGORICAL_FEATURES = [
    "person_home_ownership",
    "loan_intent",
    "cb_person_default_on_file",
]

# Ordinal categoricals: encoded with their natural order preserved
ORDINAL_FEATURES = ["loan_grade"]

ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES + ORDINAL_FEATURES
