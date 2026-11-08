import hashlib
from collections.abc import Iterable, Iterator
from copy import copy
from math import isfinite
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Literal

import numpy as np
import torch

from hft.data.datasets import SequenceBatch, SequenceDataset
from hft.models.base import BaseModel, PyTorchModel, _preserve_rng
from hft.utils import GlobalAccumulator

if TYPE_CHECKING:
    from hft.models.training import TrainingConfig


def evaluate(
    model: BaseModel,
    data: Iterable[SequenceBatch],
    *,
    split: str,
    scoring_policy: str = "official",
    artifact: str | None = None,
    max_sequences: int | None = None,
    device: str | torch.device | None = None,
    batch_size: int = 1,
    chunk_length: int = 512,
) -> dict[str, object]:
    """Scores batches globally using the official mask and optional device inference."""
    if scoring_policy not in {"official", "need_prediction"}:
        raise ValueError("unknown scoring policy")
    if scoring_policy == "need_prediction" and split != "train":
        raise ValueError("need_prediction-only diagnostics require split=train")
    for name, value in (("batch_size", batch_size), ("chunk_length", chunk_length)):
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    target = torch.device("cpu" if device is None else device)
    if target.type == "cuda" and target.index is None:
        target = torch.device("cuda", torch.cuda.current_device())
    if not isinstance(model, PyTorchModel) and target.type != "cpu":
        raise ValueError("device inference requires a PyTorchModel")
    start = perf_counter()
    accumulator = GlobalAccumulator()
    seen = set()
    ids, scoring_digest = [], hashlib.sha256()
    predictions_source = (
        model.predict_on_device(
            data, device=target, batch_size=batch_size, chunk_length=chunk_length
        )
        if isinstance(model, PyTorchModel) and hasattr(model.network, "initial_state")
        else model.predict(data)
    )
    for output in predictions_source:
        batch = output.sequence
        batch.validate()
        if batch.seq_ix in seen:
            raise ValueError("duplicate prediction sequence")
        seen.add(batch.seq_ix)
        ids.append(int(batch.seq_ix))
        if batch.targets is None:
            raise ValueError("evaluation requires targets")
        if scoring_policy == "official" and batch.is_scored is None:
            raise ValueError("official scoring requires is_scored")
        mask = batch.need_prediction.copy()
        if scoring_policy == "official":
            mask &= batch.is_scored
        scoring_digest.update(str(int(batch.seq_ix)).encode() + b"\0")
        scoring_digest.update(np.ascontiguousarray(mask).tobytes())
        scoring_digest.update(np.ascontiguousarray(batch.targets[mask]).tobytes())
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
        sequence_ids=ids,
        scoring_digest=scoring_digest.hexdigest(),
        device=str(target),
        batch_size=batch_size,
        chunk_length=chunk_length,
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
    training: "TrainingConfig | None" = None,
    device: str | torch.device | None = None,
    batch_size: int | None = None,
    chunk_length: int | None = None,
) -> dict:
    """Evaluates a PyTorch snapshot and records its completed-batch position."""
    if scope not in {"mini", "full", "limited"}:
        raise ValueError("unknown validation scope")
    if device is None:
        device = getattr(training, "device", "cpu")
    if batch_size is None:
        batch_size = getattr(training, "batch_size", 1)
    if chunk_length is None:
        chunk_length = getattr(training, "chunk_length", 100)
    with _preserve_rng(device):
        # predict_on_device owns the network snapshot; histories and optimizer
        # payloads need no additional copy just to allow an in-progress model.
        snapshot = copy(model)
        snapshot.fitted = True
        limit = data.max_sequences if isinstance(data, SequenceDataset) else None
        report = evaluate(
            snapshot,
            data,
            split="valid",
            artifact=str(artifact) if artifact is not None else None,
            max_sequences=limit,
            device=device,
            batch_size=batch_size,
            chunk_length=chunk_length,
        )
        ids = report["sequence_ids"]
        report.update(
            scope=scope,
            epoch=epoch,
            train_batches_seen=train_batches_seen,
            validation_seq_ids=ids,
            validation_sample_batches=len(ids),
            duration_seconds=report["elapsed_seconds"],
        )
        return report


def evaluate_checkpoints(
    paths: Iterable[Path],
    data: Iterable[SequenceBatch],
    *,
    device: str | torch.device = "cpu",
    batch_size: int = 1,
    chunk_length: int = 512,
    scope: Literal["mini", "full", "limited"] = "full",
) -> dict:
    """Ranks checkpoints on identical batches and masks without writing artifacts.

    Quality ties retain input order. Failed or numerically unstable checkpoints
    remain in the report after valid candidates and cannot be selected. A source
    that changes its batch IDs, scored targets or masks between candidates raises.
    """
    from hft.models.artifacts import load_model

    paths = tuple(Path(path) for path in paths)
    if not paths:
        raise ValueError("checkpoint comparison requires at least one path")
    if scope not in {"mini", "full", "limited"}:
        raise ValueError("unknown validation scope")
    if isinstance(data, Iterator):
        raise ValueError("checkpoint comparison requires a re-iterable source")
    for name, value in (("batch_size", batch_size), ("chunk_length", chunk_length)):
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    reports, expected_digest, ids = [], None, None
    with _preserve_rng(device):
        for path in paths:
            start = perf_counter()
            try:
                model = load_model(path)
                state = model._resume_state
                epoch = model.selected_epoch
                if state is not None:
                    epoch = state.next_epoch - (state.next_batch_index == 0)
                report = evaluate_validation(
                    model,
                    data,
                    epoch=epoch,
                    train_batches_seen=state.train_batches_seen if state is not None else 0,
                    artifact=path,
                    scope=scope,
                    device=device,
                    batch_size=batch_size,
                    chunk_length=chunk_length,
                )
                if not isfinite(report["weighted_pearson"]):
                    raise ValueError("nonfinite checkpoint score")
                report.update(
                    unstable=False,
                    error=None,
                    stage_id=model.stage_id,
                    next_batch_index=state.next_batch_index if state is not None else None,
                    optimizer_steps=state.optimizer_steps if state is not None else None,
                )
            except (ValueError, RuntimeError, OSError) as error:
                report = dict(
                    artifact=str(path),
                    scope=scope,
                    device=str(torch.device(device)),
                    batch_size=batch_size,
                    chunk_length=chunk_length,
                    weighted_pearson=None,
                    t0=None,
                    t1=None,
                    unstable=True,
                    error=str(error),
                    duration_seconds=perf_counter() - start,
                )
            else:
                if expected_digest is None:
                    expected_digest = report["scoring_digest"]
                    ids = report["validation_seq_ids"]
                elif (
                    report["scoring_digest"] != expected_digest
                    or report["validation_seq_ids"] != ids
                ):
                    raise ValueError(
                        "checkpoint scoring data changed: require the same IDs and masks"
                    )
            reports.append(report)
    reports.sort(key=lambda report: (report["unstable"], -(report["weighted_pearson"] or 0)))
    selected = next((report for report in reports if not report["unstable"]), None)
    return dict(
        scope=scope,
        device=selected["device"] if selected is not None else str(torch.device(device)),
        batch_size=batch_size,
        chunk_length=chunk_length,
        validation_seq_ids=ids or [],
        validation_sample_batches=len(ids or []),
        reports=reports,
        selected=selected,
    )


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
