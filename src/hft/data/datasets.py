"""One project batch is one complete, independent sequence."""

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from hft.utils import FEATURE_COLUMNS, SEQUENCE_LENGTH, TARGET_COLUMNS, WARMUP

from .masks import MaskSource


@dataclass(frozen=True)
class SequenceBatch:
    seq_ix: int
    steps: np.ndarray
    features: np.ndarray
    targets: np.ndarray | None
    need_prediction: np.ndarray
    is_scored: np.ndarray | None

    def validate(self):
        if not np.array_equal(self.steps, np.arange(SEQUENCE_LENGTH)):
            raise ValueError("sequence must contain ordered steps 0..19999")
        if self.features.shape != (SEQUENCE_LENGTH, 112) or not np.isfinite(self.features).all():
            raise ValueError("expected 20000 rows of 112 finite features")
        if self.need_prediction.dtype != np.bool_ or not np.array_equal(
            self.need_prediction, self.steps >= WARMUP
        ):
            raise ValueError("invalid need_prediction/warm-up contract")
        if self.targets is not None and (
            self.targets.shape != (SEQUENCE_LENGTH, 2) or not np.isfinite(self.targets).all()
        ):
            raise ValueError("expected two finite targets per step")
        if self.is_scored is not None and (
            self.is_scored.shape != (SEQUENCE_LENGTH,)
            or self.is_scored.dtype != np.bool_
            or self.is_scored[:WARMUP].any()
        ):
            raise ValueError("invalid scoring mask")


class SequenceDataset:
    def __init__(
        self, path: Path, *, mask_path: Path | None = None, max_sequences: int | None = None
    ):
        if max_sequences is not None and (type(max_sequences) is not int or max_sequences <= 0):
            raise ValueError("max_sequences must be a positive integer or None")
        self.path = Path(path)
        self.mask_path = Path(mask_path) if mask_path is not None else None
        self.max_sequences = max_sequences

    def __iter__(self) -> Iterator[SequenceBatch]:
        parquet = pq.ParquetFile(self.path)
        names = parquet.schema_arrow.names
        required = ["seq_ix", "step_in_seq", "need_prediction", *FEATURE_COLUMNS]
        if not set(required).issubset(names):
            raise ValueError(f"missing required columns: {sorted(set(required) - set(names))}")
        present_targets = set(TARGET_COLUMNS).intersection(names)
        if present_targets and len(present_targets) != 2:
            raise ValueError("both target columns must be present or absent")
        columns = required + ([*TARGET_COLUMNS] if present_targets else [])
        if "is_scored" in names:
            columns.append("is_scored")
        masks = MaskSource(self.mask_path) if self.mask_path is not None else None
        seen = set()
        count = min(parquet.num_row_groups, self.max_sequences or parquet.num_row_groups)
        for group in range(count):
            table = parquet.read_row_group(group, columns=columns, use_threads=False)
            ids = table["seq_ix"].to_numpy()
            if len(ids) != SEQUENCE_LENGTH or not np.all(ids == ids[0]):
                raise ValueError("each row group must contain one complete 20000-step sequence")
            seq = int(ids[0])
            if seq in seen:
                raise ValueError("duplicate sequence ID")
            seen.add(seq)
            features = np.column_stack([table[c].to_numpy() for c in FEATURE_COLUMNS])
            targets = (
                np.column_stack([table[c].to_numpy() for c in TARGET_COLUMNS])
                if present_targets
                else None
            )
            scored = table["is_scored"].to_numpy() if "is_scored" in names else None
            if masks is not None:
                external = masks.get(seq)
                if scored is not None and not np.array_equal(scored, external):
                    raise ValueError("embedded and external mask disagree")
                scored = external
            batch = SequenceBatch(
                seq,
                table["step_in_seq"].to_numpy(),
                features.astype(np.float32),
                targets.astype(np.float32) if targets is not None else None,
                table["need_prediction"].to_numpy(),
                scored,
            )
            batch.validate()
            yield batch
        if masks is not None and self.max_sequences is None and set(masks.groups) != seen:
            raise ValueError("external mask sequence keys do not match dataset")
