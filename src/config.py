"""Central configuration: paths and constants used across the project.

Keeping these in one place means notebooks, training scripts and prediction
scripts never disagree about where files live or which random seed to use.
"""

from pathlib import Path

# Project root = one level above this file (src/ -> project root)
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"

RAW_DATA_FILE = DATA_DIR / "credit_risk_dataset.csv"
FINAL_MODEL_FILE = MODELS_DIR / "final_model.joblib"
BEST_PARAMS_FILE = OUTPUTS_DIR / "best_params.json"

# Kaggle dataset identifier (downloaded with kagglehub)
KAGGLE_DATASET = "laotse/credit-risk-dataset"

# Modelling constants
TARGET = "loan_status"  # 1 = borrower defaulted, 0 = loan repaid
TEST_SIZE = 0.2
RANDOM_STATE = 42
