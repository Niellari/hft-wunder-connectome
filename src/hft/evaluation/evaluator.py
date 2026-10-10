from collections.abc import Iterable
from time import perf_counter

import numpy as np

from hft.data.datasets import SequenceBatch
from hft.models.base import BaseModel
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
