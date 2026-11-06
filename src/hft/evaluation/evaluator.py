import random
from collections.abc import Iterable
from copy import deepcopy
from pathlib import Path
from time import perf_counter
from typing import Literal

import numpy as np
import torch

from hft.data.datasets import SequenceBatch, SequenceDataset
from hft.models.base import BaseModel, PyTorchModel
from hft.utils import GlobalAccumulator


def evaluate(
    model: BaseModel,
    data: Iterable[SequenceBatch],
    *,
    split: str,
    scoring_policy: str = "official",
    artifact: str | None = None,
    max_sequences: int | None = None,
) -> dict[str, object]:
    if scoring_policy not in {"official", "need_prediction"}:
        raise ValueError("unknown scoring policy")
    if scoring_policy == "need_prediction" and split != "train":
        raise ValueError("need_prediction-only diagnostics require split=train")
    start = perf_counter()
    accumulator = GlobalAccumulator()
    seen = set()
    for output in model.predict(data):
        batch = output.sequence
        batch.validate()
        if batch.seq_ix in seen:
            raise ValueError("duplicate prediction sequence")
        seen.add(batch.seq_ix)
        if batch.targets is None:
            raise ValueError("evaluation requires targets")
        if scoring_policy == "official" and batch.is_scored is None:
            raise ValueError("official scoring requires is_scored")
        mask = batch.need_prediction.copy()
        if scoring_policy == "official":
            mask &= batch.is_scored
        predictions = np.asarray(output.predictions)
        if (
            predictions.shape != batch.targets.shape
            or not np.isfinite(predictions[batch.need_prediction]).all()
        ):
            raise ValueError("invalid required predictions")
        accumulator.add(batch.targets, predictions, mask)
    report = accumulator.result()
    report.update(
        split=split,
        scoring_policy=scoring_policy,
        max_sequences=max_sequences,
        artifact=artifact,
        elapsed_seconds=perf_counter() - start,
        rows_seen=accumulator.blocks_seen * 20_000,
    )
    return report


def evaluate_validation(
    model: PyTorchModel,
    data,
    *,
    epoch: int,
    train_batches_seen: int,
    artifact: Path | None,
    scope: Literal["mini", "full", "limited"],
) -> dict:
    """Evaluates a PyTorch snapshot and records its completed-batch position."""
    numpy_rng = np.random.get_state()
    python_rng = random.getstate()
    devices = list(range(torch.cuda.device_count())) if torch.cuda.is_initialized() else []
    try:
        with torch.random.fork_rng(devices=devices):
            snapshot = deepcopy(model)
            snapshot.fitted = True
            snapshot.network.eval()
            limit = data.max_sequences if isinstance(data, SequenceDataset) else None
            report = evaluate(
                snapshot,
                data,
                split="valid",
                artifact=str(artifact) if artifact is not None else None,
                max_sequences=limit,
            )
            ids = (
                list(data.sequence_ids)
                if isinstance(data, SequenceDataset)
                else [int(batch.seq_ix) for batch in data]
            )
            report.update(
                scope=scope,
                epoch=epoch,
                train_batches_seen=train_batches_seen,
                validation_seq_ids=ids,
                validation_sample_batches=len(ids),
                duration_seconds=report["elapsed_seconds"],
            )
            return report
    finally:
        np.random.set_state(numpy_rng)
        random.setstate(python_rng)


def calibration_predictions(model, predictor, batch):
    """Run one complete batch once, retaining raw predictions for both scores."""
    model.validate_batch(batch)
    if batch.targets is None or batch.is_scored is None:
        raise ValueError("calibration requires targets and official is_scored mask")
    predictor.reset()
    predictions = np.empty((len(batch.steps), 2), np.float32)
    for i, features in enumerate(batch.features):
        predictions[i] = predictor.predict_step(features)
    return predictions


class CalibrationComparison:
    """Raw and affine-calibrated official scores from one inference pass."""

    _counts = ("blocks_seen", "selected_rows", "nonempty_blocks")
    _arrays = ("weight", "mean_y", "mean_p", "m2_y", "m2_p", "cross")

    def __init__(self):
        self.raw, self.calibrated = GlobalAccumulator(), GlobalAccumulator()

    def add(self, batch, raw, calibration):
        from hft.models.gru import validate_affine_calibration

        calibration = validate_affine_calibration(calibration)
        mask = batch.need_prediction & batch.is_scored
        adjusted = raw * np.asarray(calibration["a"], np.float32)
        adjusted = adjusted + np.asarray(calibration["b"], np.float32)
        self.raw.add(batch.targets, raw, mask)
        self.calibrated.add(batch.targets, adjusted, mask)

    def merge(self, other):
        for name in ("raw", "calibrated"):
            a, b = getattr(self, name), getattr(other, name)
            total = a.weight + b.weight
            ratio = np.divide(b.weight, total, out=np.zeros(2), where=total > 0)
            correction = a.weight * ratio
            dy, dp = b.mean_y - a.mean_y, b.mean_p - a.mean_p
            a.m2_y += b.m2_y + dy * dy * correction
            a.m2_p += b.m2_p + dp * dp * correction
            a.cross += b.cross + dy * dp * correction
            a.mean_y += dy * ratio
            a.mean_p += dp * ratio
            a.weight = total
            for key in self._counts:
                setattr(a, key, getattr(a, key) + getattr(b, key))

    def to_dict(self):
        return {
            name: {
                **{k: getattr(getattr(self, name), k) for k in self._counts},
                **{k: getattr(getattr(self, name), k).tolist() for k in self._arrays},
            }
            for name in ("raw", "calibrated")
        }

    @classmethod
    def from_dict(cls, value):
        result = cls()
        for name in ("raw", "calibrated"):
            accumulator = getattr(result, name)
            for key in cls._counts:
                count = value[name][key]
                if type(count) is not int or count < 0:
                    raise ValueError("invalid comparison statistics count")
                setattr(accumulator, key, count)
            for key in cls._arrays:
                array = np.asarray(value[name][key], np.float64)
                if (
                    array.shape != (2,)
                    or not np.isfinite(array).all()
                    or (key in ("weight", "m2_y", "m2_p") and (array < 0).any())
                ):
                    raise ValueError("invalid comparison statistics moments")
                setattr(accumulator, key, array)
        return result

    def result(self):
        return dict(raw=self.raw.result(), calibrated=self.calibrated.result())
