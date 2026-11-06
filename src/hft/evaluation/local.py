"""Reproducible sequence-level local evaluation on labeled training data."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from hft.data import SequenceDataset
from hft.models.base import BaseModel
from hft.utils import GlobalAccumulator


@dataclass(frozen=True)
class LocalSplit:
    """Immutable assignment of independent batches to local roles."""

    format_version: int
    source: dict[str, Any]
    seed: int
    train: tuple[int, ...]
    selection: tuple[int, ...]
    holdout: tuple[int, ...]

    def ids(self, role: str) -> frozenset[int]:
        try:
            return frozenset(getattr(self, role))
        except AttributeError as error:
            raise ValueError("role must be train, selection, or holdout") from error

    def validate(self) -> None:
        roles = (self.train, self.selection, self.holdout)
        if self.format_version != 1 or not all(roles):
            raise ValueError("local split must contain all three nonempty roles")
        flattened = [item for role in roles for item in role]
        if len(flattened) != len(set(flattened)):
            raise ValueError("local split roles overlap")


def _source_identity(path: Path, parquet: pq.ParquetFile) -> dict[str, Any]:
    return {
        "path": str(path.resolve()),
        "bytes": path.stat().st_size,
        "row_groups": parquet.num_row_groups,
        "schema": str(parquet.schema_arrow),
    }


def _sequence_ids(parquet: pq.ParquetFile) -> list[int]:
    index = parquet.schema_arrow.names.index("seq_ix")
    ids: list[int] = []
    for group in range(parquet.num_row_groups):
        statistics = parquet.metadata.row_group(group).column(index).statistics
        if statistics is not None and statistics.has_min_max:
            lower, upper = int(statistics.min), int(statistics.max)
            if lower != upper:
                raise ValueError("each row group must contain one sequence ID")
            ids.append(lower)
            continue
        values = parquet.read_row_group(group, columns=["seq_ix"], use_threads=False)[
            "seq_ix"
        ].to_numpy()
        if len(values) == 0 or not np.all(values == values[0]):
            raise ValueError("each row group must contain one sequence ID")
        ids.append(int(values[0]))
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate sequence ID")
    return ids


def _stable_order(ids: list[int], seed: int) -> list[int]:
    def key(seq_ix: int) -> bytes:
        return hashlib.blake2b(f"{seed}:{seq_ix}".encode(), digest_size=16).digest()

    return sorted(ids, key=key)


def create_local_split(
    data_path: Path,
    output_path: Path,
    *,
    seed: int = 20261013,
    selection_fraction: float = 0.1,
    holdout_fraction: float = 0.1,
) -> LocalSplit:
    """Create, never replace, a deterministic three-way split by batch ID."""
    if not 0 < selection_fraction < 1 or not 0 < holdout_fraction < 1:
        raise ValueError("split fractions must be between zero and one")
    if selection_fraction + holdout_fraction >= 1:
        raise ValueError("selection and holdout fractions must leave training data")
    data_path = Path(data_path)
    output_path = Path(output_path)
    if output_path.exists():
        raise FileExistsError(f"local split already exists: {output_path}")
    parquet = pq.ParquetFile(data_path)
    ids = _stable_order(_sequence_ids(parquet), seed)
    selection_count = round(len(ids) * selection_fraction)
    holdout_count = round(len(ids) * holdout_fraction)
    if min(selection_count, holdout_count, len(ids) - selection_count - holdout_count) < 1:
        raise ValueError("dataset is too small for the requested three-way split")
    split = LocalSplit(
        format_version=1,
        source=_source_identity(data_path, parquet),
        seed=seed,
        train=tuple(sorted(ids[: len(ids) - selection_count - holdout_count])),
        selection=tuple(sorted(ids[len(ids) - selection_count - holdout_count : -holdout_count])),
        holdout=tuple(sorted(ids[-holdout_count:])),
    )
    split.validate()
    _write_json(output_path, {**asdict(split), "created_at_utc": datetime.now(UTC).isoformat()})
    return split


def load_local_split(path: Path, data_path: Path) -> LocalSplit:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    split = LocalSplit(
        format_version=payload["format_version"],
        source=payload["source"],
        seed=payload["seed"],
        train=tuple(payload["train"]),
        selection=tuple(payload["selection"]),
        holdout=tuple(payload["holdout"]),
    )
    split.validate()
    parquet = pq.ParquetFile(data_path)
    if split.source != _source_identity(Path(data_path), parquet):
        raise ValueError("local split source does not match the supplied data")
    return split


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"output already exists: {path}")
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
    try:
        temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
        if os.name == "nt":
            os.rename(temporary, path)
        else:
            os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def evaluate_local_run(
    model: BaseModel,
    data_path: Path,
    split: LocalSplit,
    *,
    role: str,
    output_dir: Path,
    model_metadata: dict[str, Any] | None = None,
    save_predictions: bool = True,
) -> dict[str, Any]:
    """Evaluate one fixed model and persist comparable sequence-level outputs.

    Local training data has no official mask, so every required non-warm-up row is
    selected. The report labels this explicitly and never calls it official score.
    """
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"local run directory already exists: {output_dir}")
    output_dir.mkdir(parents=True)
    started = perf_counter()
    accumulator = GlobalAccumulator()
    prediction_dir = output_dir / "predictions"
    if save_predictions:
        prediction_dir.mkdir()
    dataset = SequenceDataset(Path(data_path), seq_ids=tuple(split.ids(role)))
    sequence_count = 0
    for output in model.predict(dataset):
        batch, predictions = output.sequence, np.asarray(output.predictions, dtype=np.float32)
        if batch.targets is None:
            raise ValueError("local evaluation requires labeled batches")
        if (
            predictions.shape != batch.targets.shape
            or not np.isfinite(predictions[batch.need_prediction]).all()
        ):
            raise ValueError("invalid required predictions")
        accumulator.add(batch.targets, predictions, batch.need_prediction)
        sequence_count += 1
        if save_predictions:
            mask = batch.need_prediction
            np.savez_compressed(
                prediction_dir / f"seq_{batch.seq_ix}.npz",
                seq_ix=np.int64(batch.seq_ix),
                step_in_seq=batch.steps[mask],
                targets=batch.targets[mask],
                predictions=predictions[mask],
            )
    if sequence_count != len(split.ids(role)):
        raise ValueError("local evaluation did not process every split batch")
    report: dict[str, Any] = accumulator.result()
    report.update(
        format_version=1,
        evaluation_kind="local_need_prediction_all_rows",
        role=role,
        sequence_count=sequence_count,
        split_seed=split.seed,
        split_source=split.source,
        elapsed_seconds=perf_counter() - started,
        model=model_metadata or {},
        predictions_saved=save_predictions,
        prediction_format="one npz per batch, required non-warm-up rows only"
        if save_predictions
        else None,
    )
    _write_json(output_dir / "metrics.json", report)
    _write_json(
        output_dir / "manifest.json",
        {
            "format_version": 1,
            "created_at_utc": datetime.now(UTC).isoformat(),
            "split": asdict(split),
            "role": role,
            "metrics": "metrics.json",
            "predictions": "predictions" if save_predictions else None,
        },
    )
    return report
