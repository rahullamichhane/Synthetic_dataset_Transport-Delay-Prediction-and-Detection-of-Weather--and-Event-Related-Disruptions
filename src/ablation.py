"""Ablation study: quantify the contribution of each feature group.

For a chosen model we retrain from scratch after removing one feature group at a
time (``weather``, ``event``, ``time``) and compare the imbalance-aware metrics
against the full-feature model. A drop in macro F1 / balanced accuracy when a
group is removed is evidence that the group carries genuine predictive signal.
"""

from __future__ import annotations

import pandas as pd

from src.models import train_and_evaluate
from src.preprocessing import (
    FEATURE_GROUPS,
    build_preprocessor,
    chronological_split,
    resolve_columns,
)

ABLATION_GROUPS = ["weather", "event", "time"]


def run_ablation(
    df: pd.DataFrame,
    model_name: str,
    train_fraction: float = 2.0 / 3.0,
) -> pd.DataFrame:
    """Run the leave-one-group-out ablation for ``model_name``."""
    rows = []

    # Full model (reference).
    full_cols = resolve_columns(None)
    X_tr, X_te, y_tr, y_te, _, _ = chronological_split(df, full_cols, train_fraction)
    _, full_metrics = train_and_evaluate(
        model_name, build_preprocessor(full_cols), X_tr, y_tr, X_te, y_te
    )
    rows.append(
        {
            "config": "full",
            "removed_group": "none",
            "n_features": len(full_cols),
            "accuracy": full_metrics["accuracy"],
            "balanced_accuracy": full_metrics["balanced_accuracy"],
            "macro_f1": full_metrics["macro_f1"],
            "specificity": full_metrics["specificity"],
            "roc_auc": full_metrics["roc_auc"],
            "pr_auc": full_metrics["pr_auc"],
        }
    )
    baseline_macro_f1 = full_metrics["macro_f1"]
    baseline_bal_acc = full_metrics["balanced_accuracy"]

    for group in ABLATION_GROUPS:
        keep_groups = [g for g in FEATURE_GROUPS if g != group]
        cols = resolve_columns(keep_groups)
        X_tr, X_te, y_tr, y_te, _, _ = chronological_split(df, cols, train_fraction)
        _, m = train_and_evaluate(
            model_name, build_preprocessor(cols), X_tr, y_tr, X_te, y_te
        )
        rows.append(
            {
                "config": f"without_{group}",
                "removed_group": group,
                "n_features": len(cols),
                "accuracy": m["accuracy"],
                "balanced_accuracy": m["balanced_accuracy"],
                "macro_f1": m["macro_f1"],
                "specificity": m["specificity"],
                "roc_auc": m["roc_auc"],
                "pr_auc": m["pr_auc"],
                "delta_macro_f1": m["macro_f1"] - baseline_macro_f1,
                "delta_balanced_accuracy": m["balanced_accuracy"] - baseline_bal_acc,
            }
        )

    return pd.DataFrame(rows)