"""Imbalance-aware evaluation metrics.

Accuracy is misleading under class imbalance, so every model is also scored with
balanced accuracy, macro F1, specificity, ROC-AUC and precision-recall
(average precision). The majority-class baseline is reported alongside so the
value of each model over a trivial predictor is explicit.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def _specificity(y_true, y_pred) -> float:
    """True-negative rate = TN / (TN + FP)."""
    tn, fp, _, _ = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return float(tn / (tn + fp)) if (tn + fp) else float("nan")


def compute_metrics(y_true, y_pred, y_prob=None) -> dict:
    """Compute the full metric suite for one model."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "specificity": _specificity(y_true, y_pred),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }

    if y_prob is not None:
        y_prob = np.asarray(y_prob)
        try:
            metrics["roc_auc"] = float(roc_auc_score(y_true, y_prob))
        except Exception:
            metrics["roc_auc"] = float("nan")
        try:
            metrics["pr_auc"] = float(average_precision_score(y_true, y_prob))
        except Exception:
            metrics["pr_auc"] = float("nan")
    else:
        metrics["roc_auc"] = float("nan")
        metrics["pr_auc"] = float("nan")

    metrics["confusion_matrix"] = confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()
    metrics["report"] = classification_report(
        y_true, y_pred, labels=[0, 1], target_names=["on_time", "delayed"],
        zero_division=0,
    )
    return metrics


def curve_data(y_true, y_prob) -> dict:
    """Return ROC and precision-recall curve arrays for plotting."""
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    prec, rec, _ = precision_recall_curve(y_true, y_prob)
    return {"fpr": fpr, "tpr": tpr, "precision": prec, "recall": rec}


def majority_baseline(y_true, y_pred) -> dict:
    """Metrics for a trivial most-frequent-class predictor."""
    return compute_metrics(y_true, y_pred)