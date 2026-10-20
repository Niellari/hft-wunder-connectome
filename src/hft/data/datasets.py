"""One project batch is one complete, independent sequence."""

import hashlib
import json
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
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
    feature_columns: tuple[str, ...] | None = None

    def validate(self):
        if not np.array_equal(self.steps, np.arange(SEQUENCE_LENGTH)):
            raise ValueError("sequence must contain ordered steps 0..19999")
        if (
            self.features.ndim != 2
            or self.features.shape[0] != SEQUENCE_LENGTH
            or self.features.shape[1] == 0
            or not np.isfinite(self.features).all()
        ):
            raise ValueError("expected 20000 rows of finite features")
        if self.feature_columns is not None and (
            len(self.feature_columns) != self.features.shape[1]
            or any(not isinstance(name, str) or not name for name in self.feature_columns)
            or len(set(self.feature_columns)) != len(self.feature_columns)
        ):
            raise ValueError("invalid feature column schema")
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
    """Reads complete Parquet batches in file order with bounded feature memory."""

    def __init__(
        self,
        path: Path,
        *,
        mask_path: Path | None = None,
        max_sequences: int | None = None,
        seq_ids: Sequence[int] | None = None,
        feature_columns: Sequence[str] | None = None,
    ):
        self.feature_columns = tuple(
            FEATURE_COLUMNS if feature_columns is None else feature_columns
        )
        if (
            isinstance(feature_columns, str)
            or not self.feature_columns
            or any(not isinstance(name, str) or not name for name in self.feature_columns)
            or len(set(self.feature_columns)) != len(self.feature_columns)
        ):
            raise ValueError("invalid feature columns")
        if max_sequences is not None and (type(max_sequences) is not int or max_sequences <= 0):
            raise ValueError("max_sequences must be a positive integer or None")
        self.path = Path(path)
        self.mask_path = Path(mask_path) if mask_path is not None else None
        self.max_sequences = max_sequences
        if seq_ids is not None:
            if any(
                isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer))
                for v in seq_ids
            ):
                raise ValueError("sequence IDs must be integers")
            seq_ids = tuple(int(v) for v in seq_ids)
            if len(set(seq_ids)) != len(seq_ids):
                raise ValueError("duplicate selected sequence ID")
        self._selection = seq_ids
        self._index = None
        self._index_stamp = None

    def groups(self) -> dict[int, int]:
        stat = self.path.stat()
        stamp = (stat.st_size, stat.st_mtime_ns)
        if self._index is not None and self._index_stamp == stamp:
            return self._index
        parquet = pq.ParquetFile(self.path)
        names = parquet.schema_arrow.names
        if "seq_ix" not in names or not pa.types.is_integer(
            parquet.schema_arrow.field("seq_ix").type
        ):
            raise ValueError("seq_ix must be an integer column")
        column = names.index("seq_ix")
        groups = {}
        for group in range(parquet.num_row_groups):
            metadata = parquet.metadata.row_group(group)
            if metadata.num_rows != SEQUENCE_LENGTH:
                raise ValueError("each row group must contain one complete 20000-step sequence")
            statistics = metadata.column(column).statistics
            if (
                statistics is not None
                and statistics.has_min_max
                and statistics.null_count == 0
                and statistics.min == statistics.max
            ):
                seq = int(statistics.min)
            else:
                ids = parquet.read_row_group(group, columns=["seq_ix"])["seq_ix"]
                values = ids.to_numpy()
                if ids.null_count or not np.all(values == values[0]):
                    raise ValueError("row group must contain one non-null sequence ID")
                seq = int(values[0])
            if seq in groups:
                raise ValueError("duplicate sequence ID")
            groups[seq] = group
        self._index, self._index_stamp = groups, stamp
        return groups

    @property
    def sequence_ids(self) -> tuple[int, ...]:
        """Returns selected IDs in source order, after applying the batch limit."""
        groups = self.groups()
        if self._selection is not None and not set(self._selection).issubset(groups):
            raise ValueError("selected sequence ID is absent from dataset")
        ids = tuple(seq for seq in groups if self._selection is None or seq in self._selection)
        return ids[: self.max_sequences] if self.max_sequences is not None else ids

    def select(self, seq_ids: Sequence[int]) -> "SequenceDataset":
        """Creates a view for explicit IDs, preserving file order and the batch limit.

        Args:
            seq_ids: Unique integer IDs present in the source file.

        Returns:
            A re-iterable dataset view; features are read only during traversal.
        """
        selected = SequenceDataset(
            self.path,
            mask_path=self.mask_path,
            max_sequences=self.max_sequences,
            seq_ids=seq_ids,
            feature_columns=self.feature_columns,
        )
        selected._index, selected._index_stamp = self.groups(), self._index_stamp
        selected.sequence_ids  # Validate requested IDs before reading features.
        return selected

    def sample(self, count: int, seed: int) -> "SequenceDataset":
        """Selects distinct batches reproducibly without modifying global RNG."""
        if type(count) is not int or count <= 0 or type(seed) is not int or seed < 0:
            raise ValueError("sample count must be positive and seed nonnegative integers")
        ids = self.sequence_ids
        if count > len(ids):
            raise ValueError("validation sample exceeds available batches")
        positions = np.random.default_rng(seed).choice(len(ids), size=count, replace=False)
        return self.select([ids[int(i)] for i in positions])

    def describe(self) -> dict:
        """Describes source metadata and effective IDs for continuation checks."""
        ids = self.sequence_ids
        stat = self.path.stat()
        return dict(
            path=str(self.path.resolve()),
            size=stat.st_size,
            mtime_ns=stat.st_mtime_ns,
            schema=str(pq.ParquetFile(self.path).schema_arrow),
            index_digest=hashlib.sha256(
                json.dumps(list(self.groups().items())).encode()
            ).hexdigest(),
            sequence_ids=list(ids),
            feature_columns=list(self.feature_columns),
            max_sequences=self.max_sequences,
            mask=MaskSource(self.mask_path).describe() if self.mask_path is not None else None,
        )

    def __iter__(self) -> Iterator[SequenceBatch]:
        return self.iter_from(0)

    def iter_from(self, start_batch: int) -> Iterator[SequenceBatch]:
        """Reads from a zero-based batch position without loading skipped features."""
        ids_to_read = self.sequence_ids
        if type(start_batch) is not int or not 0 <= start_batch <= len(ids_to_read):
            raise ValueError("start_batch is outside dataset")
        parquet = pq.ParquetFile(self.path)
        names = parquet.schema_arrow.names
        required = ["seq_ix", "step_in_seq", "need_prediction", *self.feature_columns]
        if not set(required).issubset(names):
            raise ValueError(f"missing required columns: {sorted(set(required) - set(names))}")
        present_targets = set(TARGET_COLUMNS).intersection(names)
        if present_targets and len(present_targets) != 2:
            raise ValueError("both target columns must be present or absent")
        columns = required + ([*TARGET_COLUMNS] if present_targets else [])
        if "is_scored" in names:
            columns.append("is_scored")
        masks = MaskSource(self.mask_path) if self.mask_path is not None else None
        if masks is not None:
            if not set(ids_to_read).issubset(masks.groups):
                raise ValueError("missing mask for selected sequence")
            if self._selection is None and self.max_sequences is None:
                if set(masks.groups) != set(ids_to_read):
                    raise ValueError("external mask sequence keys do not match dataset")
        for selected_id in ids_to_read[start_batch:]:
            group = self.groups()[selected_id]
            table = parquet.read_row_group(group, columns=columns, use_threads=True)
            ids = table["seq_ix"].to_numpy()
            if len(ids) != SEQUENCE_LENGTH or not np.all(ids == ids[0]):
                raise ValueError("each row group must contain one complete 20000-step sequence")
            seq = int(ids[0])
            if seq != selected_id:
                raise ValueError("sequence index does not match file contents")
            features = np.column_stack([table[c].to_numpy() for c in self.feature_columns])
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
                self.feature_columns,
            )
            batch.validate()
            yield batch
