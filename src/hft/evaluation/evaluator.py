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
