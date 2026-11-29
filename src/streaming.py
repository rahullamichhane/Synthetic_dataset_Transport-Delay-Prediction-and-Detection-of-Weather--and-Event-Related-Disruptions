"""Rolling-window prediction over real records (real data only).

The dashboard replays the real chronological test set through the trained
pipelines in time order. No synthetic data is used anywhere.
"""

from __future__ import annotations

import time
from collections import deque
from typing import Deque, Dict, Iterable, List

import numpy as np
import pandas as pd

# Real feature schema the trained pipelines expect (see src/data_real.py).
FEATURE_COLUMNS = [
    "hour",
    "day_of_week",
    "is_peak_hour",
    "is_weekend",
    "month",
    "temperature",
    "precipitation",
    "weather_condition",
    "event_type",
    "route_type",
    "direction",
    "route_id",
]


class StreamingPredictor:
    """Maintains a rolling window of predictions from a stream of real records."""

    def __init__(self, window_size: int = 100) -> None:
        self.window_size = window_size
        self.history: Deque[dict] = deque(maxlen=window_size)
        self.model_predictions: Dict[str, Deque[int]] = {}

    def register_model(self, name: str) -> None:
        if name not in self.model_predictions:
            self.model_predictions[name] = deque(maxlen=self.window_size)

    def add_record(self, record: dict, predictions: Dict[str, int]) -> None:
        entry = dict(record)
        entry.update({f"pred_{k}": v for k, v in predictions.items()})
        self.history.append(entry)
        for name, pred in predictions.items():
            self.model_predictions.setdefault(
                name, deque(maxlen=self.window_size)
            ).append(pred)

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(self.history)

    def recent_delay_rate(self, model_name: str | None = None) -> float:
        """Fraction of records predicted as delayed in the window."""
        if model_name is None:
            if not self.history:
                return 0.0
            preds = [r.get("delay_label", 0) for r in self.history]
            return float(np_mean(preds))
        dq = self.model_predictions.get(model_name)
        if not dq:
            return 0.0
        return float(np_mean(list(dq)))


def np_mean(values: List[float]) -> float:
    return float(sum(values)) / len(values) if values else 0.0


def simulate_stream(
    records: Iterable[dict],
    pipelines: Dict,
    predictor: StreamingPredictor,
    delay_seconds: float = 0.0,
) -> List[dict]:
    """Push real records (dicts already in the feature schema) through models."""
    results: List[dict] = []
    for record in records:
        row = pd.DataFrame([{k: record[k] for k in FEATURE_COLUMNS if k in record}])
        predictions: Dict[str, int] = {}
        for name, pipeline in pipelines.items():
            try:
                pred = int(pipeline.predict(row)[0])
            except Exception:
                pred = 0
            predictions[name] = pred
        predictor.add_record(record, predictions)
        results.append({**record, **predictions})
        if delay_seconds:
            time.sleep(delay_seconds)
    return results