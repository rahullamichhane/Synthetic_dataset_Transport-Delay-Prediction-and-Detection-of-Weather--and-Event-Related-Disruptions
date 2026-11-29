"""Preprocessing utilities for the real TTC delay dataset.

Key design points
-----------------
* Features are organised into named **groups** (``time``, ``weather``, ``event``,
  ``network``) so the ablation study can drop a whole group at once.
* Evaluation uses a **chronological split** (train on the earlier part of the
  year, test on the later part) rather than a random split, so we measure
  whether *future* delays can be predicted from past behaviour.
* The target ``delay_label`` and the leakage columns (``delay_minutes``,
  ``incident``, ``min_gap`` ...) are never fed to a model.
"""

from __future__ import annotations

from typing import Iterable, Sequence

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data_real import (
    ALL_FEATURES,
    CATEGORICAL_FEATURES,
    FEATURE_GROUPS,
    NUMERIC_FEATURES,
    TARGET,
)

__all__ = [
    "FEATURE_GROUPS",
    "NUMERIC_FEATURES",
    "CATEGORICAL_FEATURES",
    "ALL_FEATURES",
    "TARGET",
    "resolve_columns",
    "build_preprocessor",
    "prepare_features",
    "chronological_split",
]


def resolve_columns(groups: Iterable[str] | None = None) -> list[str]:
    """Return the feature columns for the named ``groups`` (default: all)."""
    if groups is None:
        return list(ALL_FEATURES)
    cols: list[str] = []
    for g in groups:
        if g not in FEATURE_GROUPS:
            raise ValueError(f"Unknown feature group '{g}'. Valid: {list(FEATURE_GROUPS)}")
        cols.extend(FEATURE_GROUPS[g])
    # Preserve canonical order, drop duplicates.
    return [c for c in ALL_FEATURES if c in set(cols)]


def build_preprocessor(columns: Sequence[str]) -> ColumnTransformer:
    """Build a ColumnTransformer over the numeric/categorical subset of ``columns``."""
    num_cols = [c for c in columns if c in NUMERIC_FEATURES]
    cat_cols = [c for c in columns if c in CATEGORICAL_FEATURES]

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
    transformers = []
    if num_cols:
        transformers.append(("num", numeric_pipeline, num_cols))
    if cat_cols:
        transformers.append(("cat", categorical_pipeline, cat_cols))
    return ColumnTransformer(transformers=transformers, remainder="drop")


def prepare_features(
    df: pd.DataFrame, columns: Sequence[str] | None = None
) -> tuple[pd.DataFrame, pd.Series]:
    """Split a dataframe into the feature matrix ``X`` and target vector ``y``."""
    cols = list(columns) if columns is not None else list(ALL_FEATURES)
    X = df[cols].copy()
    y = df[TARGET].astype(int)
    return X, y


def chronological_split(
    df: pd.DataFrame,
    columns: Sequence[str] | None = None,
    train_fraction: float = 2.0 / 3.0,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Timestamp, pd.Timestamp]:
    """Chronological (time-ordered) train/test split.

    The dataset is sorted by ``timestamp``; the first ``train_fraction`` of the
    timeline is used for training and the remainder for testing. Returns the
    split arrays plus the ``(train_end, test_start)`` boundary timestamps.
    """
    ordered = df.sort_values("timestamp").reset_index(drop=True)
    n = len(ordered)
    cut = int(n * train_fraction)
    train_df, test_df = ordered.iloc[:cut], ordered.iloc[cut:]

    cols = list(columns) if columns is not None else list(ALL_FEATURES)
    X_train, y_train = prepare_features(train_df, cols)
    X_test, y_test = prepare_features(test_df, cols)

    boundary = (
        train_df["timestamp"].max(),
        test_df["timestamp"].min(),
    )
    return X_train, X_test, y_train, y_test, boundary[0], boundary[1]