"""
Module 1: 5-minute lane volume forecaster.

On first use a synthetic 1,000-row dataset is generated, a multi-output
RandomForestRegressor is trained and saved to ``central_hub/forecaster.pkl``.
Later runs load the pickle. ``predict_5min_volume`` maps the current lane
vehicle counts to the predicted number of vehicles per lane over the next
five minutes.
"""

from __future__ import annotations

import logging
import pickle
import threading
from datetime import datetime
from pathlib import Path
from typing import Mapping, Optional, Union

import numpy as np
from sklearn.ensemble import RandomForestRegressor

LOGGER = logging.getLogger("central_hub.forecaster")

LANES: tuple[str, ...] = ("N", "S", "E", "W")
MODEL_PATH = Path(__file__).resolve().parent / "forecaster.pkl"
DATASET_ROWS = 1000
RANDOM_SEED = 42
MODEL_VERSION = 1

_model_lock = threading.Lock()
_model: Optional[RandomForestRegressor] = None


def _hour_factor(hour: np.ndarray) -> np.ndarray:
    """Rush-hour demand multiplier (peaks around 08:30 and 17:30)."""
    morning = np.exp(-((hour - 8.5) ** 2) / 4.0)
    evening = np.exp(-((hour - 17.5) ** 2) / 4.0)
    return 0.6 + 0.9 * morning + 1.0 * evening


def generate_synthetic_dataset(
    rows: int = DATASET_ROWS, seed: int = RANDOM_SEED
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(X, y)``: X = [N, S, E, W counts, hour], y = next 5 min volume per lane."""
    rng = np.random.default_rng(seed)
    hour = rng.uniform(0.0, 24.0, size=rows)
    lane_bias = np.array([1.15, 1.0, 0.9, 0.95])
    base = rng.uniform(0.0, 40.0, size=(rows, 1)) * _hour_factor(hour)[:, None] / 1.2
    counts = np.clip(base * lane_bias + rng.normal(0.0, 3.0, size=(rows, 4)), 0, 60).round()
    # Next 5 minutes: current standing vehicles plus arrivals driven by demand and time of day.
    arrivals = counts * (3.0 + 1.2 * _hour_factor(hour)[:, None])
    volume = np.clip(arrivals + rng.normal(0.0, 6.0, size=(rows, 4)), 0, None).round()
    return np.column_stack([counts, hour]), volume


def train_and_save(path: Path = MODEL_PATH) -> RandomForestRegressor:
    """Train on a fresh synthetic dataset and persist the model."""
    features, targets = generate_synthetic_dataset()
    model = RandomForestRegressor(
        n_estimators=120, max_depth=14, random_state=RANDOM_SEED, n_jobs=1
    )
    model.fit(features, targets)
    try:
        with open(path, "wb") as handle:
            pickle.dump({"version": MODEL_VERSION, "model": model}, handle)
        LOGGER.info("Forecaster trained on %d rows and saved to %s", DATASET_ROWS, path)
    except OSError as exc:
        LOGGER.warning("Could not save forecaster pickle (%s); using in-memory model", exc)
    return model


def load_or_train(path: Path = MODEL_PATH) -> RandomForestRegressor:
    """Load ``forecaster.pkl`` or create it when missing or unreadable."""
    global _model
    with _model_lock:
        if _model is not None:
            return _model
        if path.exists():
            try:
                with open(path, "rb") as handle:
                    blob = pickle.load(handle)
                if isinstance(blob, dict) and blob.get("version") == MODEL_VERSION:
                    _model = blob["model"]
                    LOGGER.info("Forecaster loaded from %s", path)
                    return _model
                LOGGER.warning("Forecaster pickle has an unexpected format; retraining")
            except Exception as exc:  # corrupt or incompatible pickle
                LOGGER.warning("Forecaster pickle unreadable (%s); retraining", exc)
        _model = train_and_save(path)
        return _model


def _as_count(value: Union[int, float, Mapping[str, object]]) -> float:
    if isinstance(value, Mapping):
        value = value.get("count", 0)  # type: ignore[assignment]
    try:
        return max(0.0, float(value))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return 0.0


def predict_5min_volume(
    lane_counts_dict: Mapping[str, Union[int, float, Mapping[str, object]]],
    hour: Optional[float] = None,
) -> dict[str, int]:
    """Predict vehicles per lane over the next 5 minutes.

    ``lane_counts_dict`` maps lane id to a vehicle count (or to a dict with a
    ``count`` key). Missing lanes count as 0. ``hour`` defaults to local time.
    """
    model = load_or_train()
    if hour is None:
        now = datetime.now()
        hour = now.hour + now.minute / 60.0
    row = [_as_count(lane_counts_dict.get(lane, 0)) for lane in LANES] + [float(hour) % 24.0]
    prediction = model.predict(np.array([row]))[0]
    return {lane: int(max(0, round(float(v)))) for lane, v in zip(LANES, prediction)}


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print(predict_5min_volume({"N": 12, "S": 8, "E": 5, "W": 7}))
