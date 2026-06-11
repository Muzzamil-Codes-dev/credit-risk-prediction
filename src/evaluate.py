"""Evaluation helpers: metrics table and standard classification plots."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.config import FIGURES_DIR


def get_scores(model, X) -> np.ndarray:
    """Continuous scores for ROC-AUC: probabilities if available, else
    decision_function (e.g. SVM without probability calibration)."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def evaluate_classifier(model, X_test, y_test) -> dict:
    """All headline metrics for a fitted classifier on the test set."""
    y_pred = model.predict(X_test)
    y_score = get_scores(model, X_test)
    return {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1": f1_score(y_test, y_pred),
        "ROC-AUC": roc_auc_score(y_test, y_score),
    }


def save_fig(name: str, fig=None) -> None:
    """Save the current (or given) figure into outputs/figures."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    (fig or plt.gcf()).savefig(FIGURES_DIR / name, dpi=150, bbox_inches="tight")


def plot_confusion_matrix(model, X_test, y_test, title="Confusion matrix"):
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_estimator(
        model, X_test, y_test, display_labels=["Repaid (0)", "Default (1)"],
        cmap="Blues", colorbar=False, ax=ax,
    )
    ax.set_title(title)
    plt.tight_layout()
    return fig


def plot_roc_curves(models: dict, X_test, y_test, title="ROC curves (test set)"):
    """Overlay ROC curves for a dict of {name: fitted_model}."""
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, model in models.items():
        RocCurveDisplay.from_estimator(model, X_test, y_test, name=name, ax=ax)
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Chance")
    ax.set_title(title)
    ax.legend(loc="lower right", fontsize=8)
    plt.tight_layout()
    return fig


def plot_pr_curves(models: dict, X_test, y_test, title="Precision-Recall curves (test set)"):
    """Overlay precision-recall curves; the dashed line is the default rate
    (the precision a random classifier would achieve)."""
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, model in models.items():
        PrecisionRecallDisplay.from_estimator(model, X_test, y_test, name=name, ax=ax)
    ax.axhline(y_test.mean(), color="k", ls="--", lw=1, label="Chance (default rate)")
    ax.set_title(title)
    ax.legend(loc="upper right", fontsize=8)
    plt.tight_layout()
    return fig


def comparison_frame(results: dict) -> pd.DataFrame:
    """Turn {model_name: {metric: value}} into a sorted comparison table."""
    return (
        pd.DataFrame(results).T
        .sort_values("ROC-AUC", ascending=False)
        .round(4)
    )
