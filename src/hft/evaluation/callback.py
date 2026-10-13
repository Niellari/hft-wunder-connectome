"""Adapter and benchmark for the competition's step-wise callback interface."""

import importlib.util
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from time import perf_counter

import numpy as np

from hft.data.datasets import SequenceBatch
from hft.models.base import PredictionBatch
from hft.utils import DataPoint


class CallbackModel:
    """Expose an inference-only callback as a streaming model for local scoring."""

    def __init__(self, factory: Callable[[], object]):
        self.factory = factory

    def predict(self, data: Iterable[SequenceBatch]) -> Iterator[PredictionBatch]:
        callback = self.factory()
        seen: set[int] = set()
        for batch in data:
            batch.validate()
            if batch.seq_ix in seen:
                raise ValueError("duplicate sequence ID")
            seen.add(batch.seq_ix)
            predictions = np.full((len(batch.steps), 2), np.nan, dtype=np.float32)
            for step, features in enumerate(batch.features):
                value = callback.predict(
                    DataPoint(
                        batch.seq_ix,
                        int(batch.steps[step]),
                        bool(batch.need_prediction[step]),
                        features,
                    )
                )
                if not batch.need_prediction[step]:
                    if value is not None:
                        raise ValueError("callback must return None during warm-up")
                    continue
                value = np.asarray(value, dtype=np.float32)
                if value.shape != (2,) or not np.isfinite(value).all():
                    raise ValueError("callback must return two finite values on required rows")
                predictions[step] = value
            yield PredictionBatch(batch, predictions)


def load_callback_factory(path: Path, class_name: str = "PredictionModel") -> Callable[[], object]:
    """Load a standalone submission callback without importing it into ``hft``."""
    path = Path(path).resolve()
    spec = importlib.util.spec_from_file_location(f"local_callback_{path.stem}", path)
    if spec is None or spec.loader is None:
        raise ValueError(f"cannot load callback module: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    factory = getattr(module, class_name, None)
    if not callable(factory):
        raise ValueError(f"callback module has no callable {class_name}")
    return factory


def benchmark_callback(
    factory: Callable[[], object],
    data: Iterable[SequenceBatch],
    *,
    expected_test_batches: int = 1_873,
) -> dict[str, float | int | bool]:
    """Measure full callback overhead on sequential batches with its own state resets."""
    batches, steps = 0, 0
    started = perf_counter()
    callback = factory()
    for batch in data:
        batch.validate()
        for step, features in enumerate(batch.features):
            value = callback.predict(
                DataPoint(
                    batch.seq_ix,
                    int(batch.steps[step]),
                    bool(batch.need_prediction[step]),
                    features,
                )
            )
            if not batch.need_prediction[step]:
                if value is not None:
                    raise ValueError("callback must return None during warm-up")
            else:
                value = np.asarray(value, dtype=np.float32)
                if value.shape != (2,) or not np.isfinite(value).all():
                    raise ValueError("callback must return two finite values on required rows")
            steps += 1
        batches += 1
    if not steps:
        raise ValueError("benchmark requires at least one batch")
    elapsed = perf_counter() - started
    estimated_full_seconds = elapsed / batches * expected_test_batches
    return {
        "batches": batches,
        "steps": steps,
        "elapsed_seconds": elapsed,
        "steps_per_second": steps / elapsed,
        "expected_test_batches": expected_test_batches,
        "estimated_full_test_seconds": estimated_full_seconds,
        "within_60_minute_limit": estimated_full_seconds <= 3_600,
    }
