"""One project batch is one complete, independent sequence."""

import hashlib
import json
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torch.utils.data import DataLoader, Dataset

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

    def loader(
        self, start_batch: int = 0, num_workers: int = 0, prefetch_factor: int = 2
    ) -> Iterator[SequenceBatch]:
        """Reads selected batches in source order with bounded worker prefetch.

        This uses a map-style PyTorch dataset and disables its automatic batching
        and tensor conversion. Closing the returned iterator closes its workers.
        Direct iteration and ``iter_from`` retain their existing behavior.
        """
        ids = self.sequence_ids
        if type(start_batch) is not int or not 0 <= start_batch <= len(ids):
            raise ValueError("start_batch is outside dataset")
        if type(num_workers) is not int or num_workers < 0:
            raise ValueError("num_workers must be a nonnegative integer")
        if type(prefetch_factor) is not int or prefetch_factor <= 0:
            raise ValueError("prefetch_factor must be a positive integer")
        self._read_masks(ids)
        source = _SequenceMapDataset(self, ids[start_batch:])
        options = {"prefetch_factor": prefetch_factor} if num_workers else {}
        loader = DataLoader(
            source,
            batch_size=None,
            shuffle=False,
            num_workers=num_workers,
            collate_fn=_identity_batch,
            generator=torch.Generator().manual_seed(0),
            **options,
        )
        return _iter_loader(loader)

    def _read_masks(self, ids: tuple[int, ...]) -> MaskSource | None:
        """Checks external mask keys against the full selected view before reading."""
        masks = MaskSource(self.mask_path) if self.mask_path is not None else None
        if masks is not None:
            if not set(ids).issubset(masks.groups):
                raise ValueError("missing mask for selected sequence")
            if self._selection is None and self.max_sequences is None:
                if set(masks.groups) != set(ids):
                    raise ValueError("external mask sequence keys do not match dataset")
        return masks

    def iter_from(self, start_batch: int) -> Iterator[SequenceBatch]:
        """Reads from a zero-based batch position without loading skipped features."""
        ids_to_read = self.sequence_ids
        if type(start_batch) is not int or not 0 <= start_batch <= len(ids_to_read):
            raise ValueError("start_batch is outside dataset")
        parquet = pq.ParquetFile(self.path)
        columns, present_targets, has_scored = self._reader_columns(parquet)
        masks = self._read_masks(ids_to_read)
        groups = self.groups()
        for selected_id in ids_to_read[start_batch:]:
            yield self._read_batch(
                parquet,
                groups[selected_id],
                selected_id,
                columns,
                present_targets,
                has_scored,
                masks,
            )

    def _reader_columns(self, parquet: pq.ParquetFile) -> tuple[list[str], bool, bool]:
        """Validates the data schema once per open Parquet reader."""
        names = parquet.schema_arrow.names
        required = ["seq_ix", "step_in_seq", "need_prediction", *self.feature_columns]
        if not set(required).issubset(names):
            raise ValueError(f"missing required columns: {sorted(set(required) - set(names))}")
        present_targets = set(TARGET_COLUMNS).intersection(names)
        if present_targets and len(present_targets) != 2:
            raise ValueError("both target columns must be present or absent")
        columns = required + ([*TARGET_COLUMNS] if present_targets else [])
        has_scored = "is_scored" in names
        if has_scored:
            columns.append("is_scored")
        return columns, bool(present_targets), has_scored

    def _read_batch(
        self,
        parquet: pq.ParquetFile,
        group: int,
        selected_id: int,
        columns: list[str],
        present_targets: bool,
        has_scored: bool,
        masks: MaskSource | None,
    ) -> SequenceBatch:
        """Reads and validates one project batch from a prepared reader."""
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
        scored = table["is_scored"].to_numpy() if has_scored else None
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
        return batch


class _SequenceMapDataset(Dataset):
    """Maps worker indices to the selected row groups without feature caching."""

    def __init__(self, data: SequenceDataset, ids: tuple[int, ...]):
        self.data = SequenceDataset(
            data.path,
            mask_path=data.mask_path,
            seq_ids=ids,
            feature_columns=data.feature_columns,
        )
        groups = data.groups()
        self.data._index = {seq: groups[seq] for seq in ids}
        self.data._index_stamp = data._index_stamp
        self.ids = ids
        self._parquet = None
        self._columns = None
        self._present_targets = False
        self._has_scored = False
        self._masks = None
        self._groups = None

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, index: int) -> SequenceBatch:
        if not 0 <= index < len(self):
            raise IndexError(index)
        if self._parquet is None:
            parquet = pq.ParquetFile(self.data.path)
            try:
                columns, present_targets, has_scored = self.data._reader_columns(parquet)
                masks = self.data._read_masks(self.ids)
                groups = self.data.groups()
            except Exception:
                parquet.close()
                raise
            self._parquet = parquet
            self._columns = columns
            self._present_targets = present_targets
            self._has_scored = has_scored
            self._masks = masks
            self._groups = groups
        selected_id = self.ids[index]
        return self.data._read_batch(
            self._parquet,
            self._groups[selected_id],
            selected_id,
            self._columns,
            self._present_targets,
            self._has_scored,
            self._masks,
        )

    def close(self) -> None:
        """Releases the local reader after loading finishes or stops early."""
        if self._parquet is not None:
            self._parquet.close()
            self._parquet = None
        if self._masks is not None:
            self._masks.parquet.close()
            self._masks = None


def _identity_batch(batch: SequenceBatch) -> SequenceBatch:
    """Keeps the project's complete batch instead of applying tensor collation."""
    return batch


def _iter_loader(loader: DataLoader) -> Iterator[SequenceBatch]:
    iterator = iter(loader)
    try:
        yield from iterator
    finally:
        shutdown = getattr(iterator, "_shutdown_workers", None)
        if shutdown is not None:
            shutdown()
        loader.dataset.close()
