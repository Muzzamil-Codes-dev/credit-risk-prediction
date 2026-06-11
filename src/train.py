"""Train the final model end-to-end and save it to models/final_model.joblib.

Run from the project root:
    python -m src.train

Uses the tuned hyperparameters found in the modelling notebook if
outputs/best_params.json exists, otherwise falls back to solid defaults.
"""

import json
import warnings

import joblib
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.config import (
    BEST_PARAMS_FILE,
    FINAL_MODEL_FILE,
    MODELS_DIR,
    RANDOM_STATE,
    TARGET,
    TEST_SIZE,
)
from src.data import download_data, load_clean
from src.evaluate import evaluate_classifier
from src.features import ALL_FEATURES, add_features
from src.preprocessing import build_preprocessor

# Cosmetic: the ColumnTransformer feeds the model a plain array, which sklearn notes
warnings.filterwarnings("ignore", message="X does not have valid feature names")

# Sensible defaults, overridden by the notebook's tuning results when available
DEFAULT_MODEL = "LightGBM"
DEFAULT_PARAMS = {
    "n_estimators": 400,
    "learning_rate": 0.05,
    "num_leaves": 31,
    "max_depth": -1,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
}


def build_estimator(name: str, params: dict):
    """Map the notebook's winning model name to a fresh estimator."""
    if name == "XGBoost":
        return XGBClassifier(tree_method="hist", eval_metric="logloss",
                             n_jobs=-1, random_state=RANDOM_STATE, **params)
    if name == "Random Forest":
        return RandomForestClassifier(n_jobs=-1, random_state=RANDOM_STATE, **params)
    return LGBMClassifier(n_jobs=-1, random_state=RANDOM_STATE, verbose=-1, **params)


def load_model_choice() -> tuple[str, dict]:
    if BEST_PARAMS_FILE.exists():
        with open(BEST_PARAMS_FILE) as f:
            saved = json.load(f)
        print(f"Loaded tuned parameters from {BEST_PARAMS_FILE}")
        return saved.get("model", DEFAULT_MODEL), saved.get("params", DEFAULT_PARAMS)
    print("No tuned parameters found - using defaults")
    return DEFAULT_MODEL, DEFAULT_PARAMS


def main() -> None:
    download_data()

    # 1. Load, clean, engineer features (row-wise rules only - no leakage)
    df = add_features(load_clean())
    X, y = df[ALL_FEATURES], df[TARGET]

    # 2. Split BEFORE fitting any preprocessing statistics
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )

    # 3. Full pipeline: preprocessing + the tuned winning model
    name, params = load_model_choice()
    model = Pipeline(
        steps=[
            ("preprocess", build_preprocessor()),
            ("model", build_estimator(name, params)),
        ]
    )
    model.fit(X_train, y_train)

    # 4. Report test metrics and persist the fitted pipeline
    metrics = evaluate_classifier(model, X_test, y_test)
    print(f"Test-set performance ({name}):")
    for k, v in metrics.items():
        print(f"  {k:<10} {v:.4f}")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, FINAL_MODEL_FILE)
    print(f"Saved final model -> {FINAL_MODEL_FILE}")


if __name__ == "__main__":
    main()
