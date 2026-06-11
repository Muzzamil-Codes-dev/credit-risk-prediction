"""Score new loan applications with the saved model.

Usage (from the project root):
    python -m src.predict                 # demo: scores 5 rows from the dataset
    python -m src.predict --input my.csv  # score your own CSV (same raw columns)
"""

import argparse
import warnings

import joblib
import pandas as pd

from src.config import FINAL_MODEL_FILE, RAW_DATA_FILE

# Cosmetic: the ColumnTransformer feeds the model a plain array, which sklearn notes
warnings.filterwarnings("ignore", message="X does not have valid feature names")
from src.features import ALL_FEATURES, add_features


def predict(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Return the input frame with default probability and predicted label."""
    model = joblib.load(FINAL_MODEL_FILE)
    X = add_features(df_raw)[ALL_FEATURES]
    out = df_raw.copy()
    out["default_probability"] = model.predict_proba(X)[:, 1].round(4)
    out["predicted_label"] = model.predict(X)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Score loan applications")
    parser.add_argument("--input", default=None, help="CSV with raw dataset columns")
    args = parser.parse_args()

    if args.input:
        df = pd.read_csv(args.input)
    else:  # demo mode: take a few rows from the raw dataset
        df = pd.read_csv(RAW_DATA_FILE).head(5).drop(columns=["loan_status"])

    result = predict(df)
    cols = ["loan_amnt", "person_income", "loan_grade",
            "default_probability", "predicted_label"]
    print(result[[c for c in cols if c in result.columns]].to_string(index=False))


if __name__ == "__main__":
    main()
