"""Machine-learning models for real TTC delay classification.

Class imbalance (~52% delayed in the real data, and far more skewed per mode) is
handled **during training only**, using two complementary strategies:

* ``class_weight="balanced"`` for Logistic Regression and Random Forest;
* ``scale_pos_weight`` for XGBoost and ``sample_weight`` for Gradient Boosting;
* training-only random oversampling of the minority class for KNN and Naive
  Bayes, which do not accept class weights.

A ``DummyClassifier`` majority-class baseline is provided so every model can be
compared against the trivial predictor (which already scores high accuracy).
"""

from __future__ import annotations

from typing import Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.utils import compute_class_weight, compute_sample_weight

from src.metrics import compute_metrics

try:  # XGBoost is optional; degrade gracefully if unavailable.
    from xgboost import XGBClassifier

    HAS_XGB = True
except Exception:  # pragma: no cover - environment dependent
    HAS_XGB = False


MODEL_NAMES = [
    "Logistic Regression",
    "Random Forest",
    "Gradient Boosting",
    "K-Nearest Neighbors",
    "Naive Bayes",
]
if HAS_XGB:
    MODEL_NAMES.append("XGBoost")

# Models that need training-only resampling because they lack class weights.
_OVERSAMPLE_MODELS = {"K-Nearest Neighbors", "Naive Bayes"}
# Models that take a per-sample weight at fit time.
_SAMPLE_WEIGHT_MODELS = {"Gradient Boosting"}


# --------------------------------------------------------------------------- #
# Classifier factory (fresh instance per fit, configured for imbalance)
# --------------------------------------------------------------------------- #
def build_classifier(name: str, y_train) -> BaseEstimator:
    """Return a fresh, imbalance-aware estimator for ``name``."""
    if name == "Logistic Regression":
        return LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
    if name == "Random Forest":
        return RandomForestClassifier(
            n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1
        )
    if name == "Gradient Boosting":
        return GradientBoostingClassifier(n_estimators=200, random_state=42)
    if name == "K-Nearest Neighbors":
        return KNeighborsClassifier(n_neighbors=7, weights="distance", n_jobs=-1)
    if name == "Naive Bayes":
        return GaussianNB()
    if name == "XGBoost" and HAS_XGB:
        classes = np.unique(y_train)
        counts = {c: int((np.asarray(y_train) == c).sum()) for c in classes}
        neg, pos = counts.get(0, 1), counts.get(1, 1)
        return XGBClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.1,
            random_state=42,
            eval_metric="logloss",
            scale_pos_weight=neg / max(pos, 1),
        )
    raise ValueError(f"Unknown model '{name}'. Available: {MODEL_NAMES}")


def _oversample(X: pd.DataFrame, y, random_state: int = 42):
    """Training-only random oversampling of the minority class."""
    y_arr = np.asarray(y)
    classes, counts = np.unique(y_arr, return_counts=True)
    if len(classes) < 2:
        return X, y
    target = int(counts.max())
    rng = np.random.RandomState(random_state)
    idx_parts = []
    for cls in classes:
        idx = np.where(y_arr == cls)[0]
        if len(idx) < target:
            extra = rng.choice(idx, size=target - len(idx), replace=True)
            idx = np.concatenate([idx, extra])
        idx_parts.append(idx)
    all_idx = np.concatenate(idx_parts)
    rng.shuffle(all_idx)
    X_bal = X.iloc[all_idx].reset_index(drop=True) if hasattr(X, "iloc") else X[all_idx]
    return X_bal, y_arr[all_idx]


# --------------------------------------------------------------------------- #
# Pipeline construction + training
# --------------------------------------------------------------------------- #
def build_model_pipeline(name: str, preprocessor, y_train=None) -> Pipeline:
    """Wrap a classifier with the shared preprocessing pipeline."""
    clf = build_classifier(name, y_train if y_train is not None else [0, 1])
    return Pipeline(steps=[("preprocessor", preprocessor), ("classifier", clf)])


def train_and_evaluate(
    name: str,
    preprocessor,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    resample: bool = True,
) -> Tuple[Pipeline, dict]:
    """Train one imbalance-aware pipeline and evaluate it on the test set."""
    pipeline = build_model_pipeline(name, preprocessor, y_train)

    if name in _OVERSAMPLE_MODELS and resample:
        X_fit, y_fit = _oversample(X_train, y_train)
        pipeline.fit(X_fit, y_fit)
    elif name in _SAMPLE_WEIGHT_MODELS:
        sw = compute_sample_weight("balanced", np.asarray(y_train))
        pipeline.fit(X_train, y_train, classifier__sample_weight=sw)
    else:
        pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    y_prob = None
    clf = pipeline.named_steps["classifier"]
    if hasattr(clf, "predict_proba"):
        y_prob = pipeline.predict_proba(X_test)[:, 1]
    elif hasattr(clf, "decision_function"):
        y_prob = clf.decision_function(pipeline.named_steps["preprocessor"].transform(X_test))
    metrics = compute_metrics(y_test, y_pred, y_prob)
    return pipeline, metrics


def train_majority_baseline(
    preprocessor,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> Tuple[Pipeline, dict]:
    """Train + evaluate the most-frequent-class baseline."""
    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", DummyClassifier(strategy="most_frequent", random_state=42)),
        ]
    )
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    return pipeline, compute_metrics(y_test, y_pred, None)


def train_all_models(
    preprocessor,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    resample: bool = True,
) -> Tuple[Dict[str, Pipeline], Dict[str, dict]]:
    """Train every configured model and return pipelines + metrics."""
    pipelines: Dict[str, Pipeline] = {}
    results: Dict[str, dict] = {}
    for name in MODEL_NAMES:
        pipeline, metrics = train_and_evaluate(
            name, preprocessor, X_train, y_train, X_test, y_test, resample=resample
        )
        pipelines[name] = pipeline
        results[name] = metrics
    return pipelines, results


def save_pipeline(pipeline: Pipeline, path: str) -> None:
    joblib.dump(pipeline, path)


def load_pipeline(path: str) -> Pipeline:
    return joblib.load(path)