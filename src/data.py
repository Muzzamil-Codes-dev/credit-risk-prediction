"""Data acquisition, loading and cleaning.

The raw file comes from Kaggle (laotse/credit-risk-dataset). Cleaning here is
deliberately limited to *row-level corrections that need no fitted statistics*
(duplicates and impossible values). Anything that must be learned from data
(imputation values, scaling, encodings) lives inside the model pipeline so it
is fitted on training data only - this is how we avoid data leakage.
"""

import shutil
from pathlib import Path

import pandas as pd

from src.config import DATA_DIR, KAGGLE_DATASET, RAW_DATA_FILE


def download_data() -> Path:
    """Download the dataset from Kaggle into data/ (skips if already present)."""
    if RAW_DATA_FILE.exists():
        print(f"Dataset already present at {RAW_DATA_FILE}")
        return RAW_DATA_FILE

    import kagglehub  # imported lazily so the rest of src works offline

    download_dir = Path(kagglehub.dataset_download(KAGGLE_DATASET))
    csv_files = list(download_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV found in Kaggle download: {download_dir}")

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy(csv_files[0], RAW_DATA_FILE)
    print(f"Downloaded {KAGGLE_DATASET} -> {RAW_DATA_FILE}")
    return RAW_DATA_FILE


def load_raw() -> pd.DataFrame:
    """Load the raw CSV exactly as downloaded."""
    return pd.read_csv(RAW_DATA_FILE)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Remove duplicates and physically impossible records.

    - Ages above 100 (the file contains values up to 144) are data-entry errors.
    - Employment length above 60 years is likewise implausible.
    NaN values are kept: missing employment length / interest rate are real
    business signals and are imputed (and flagged) inside the pipeline.
    """
    df = df.drop_duplicates().copy()
    df = df[df["person_age"] <= 100]
    # NaN > 60 evaluates to False, so rows with missing emp_length are kept
    df = df[~(df["person_emp_length"] > 60)]
    return df.reset_index(drop=True)


def load_clean() -> pd.DataFrame:
    """Convenience: load and clean in one call."""
    return clean_data(load_raw())


if __name__ == "__main__":
    download_data()
    df = load_clean()
    print(f"Clean dataset: {df.shape[0]} rows x {df.shape[1]} columns")
