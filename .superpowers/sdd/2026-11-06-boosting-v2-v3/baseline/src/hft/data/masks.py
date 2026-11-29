"""Bounded-memory mask lookup, aligned by sequence and step keys."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from hft.utils import SEQUENCE_LENGTH, WARMUP


class MaskSource:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.parquet = pq.ParquetFile(self.path)
        if set(self.parquet.schema_arrow.names) != {"seq_ix", "step_in_seq", "is_scored"}:
            raise ValueError("external mask must contain seq_ix, step_in_seq, is_scored")
        self.groups = {}
        for group in range(self.parquet.num_row_groups):
            ids = self.parquet.read_row_group(group, columns=["seq_ix"])["seq_ix"].to_numpy()
            if len(ids) != SEQUENCE_LENGTH or not np.all(ids == ids[0]):
                raise ValueError("mask row group must contain one complete sequence")
            seq = int(ids[0])
            if seq in self.groups:
                raise ValueError("duplicate sequence in external mask")
            self.groups[seq] = group

    def describe(self) -> dict:
        """Returns mask file metadata and a digest of its ordered batch index."""
        stat = self.path.stat()
        return dict(
            path=str(self.path.resolve()),
            size=stat.st_size,
            mtime_ns=stat.st_mtime_ns,
            schema=str(self.parquet.schema_arrow),
            index_digest=hashlib.sha256(json.dumps(list(self.groups.items())).encode()).hexdigest(),
        )

    def get(self, seq_ix: int) -> np.ndarray:
        if seq_ix not in self.groups:
            raise ValueError(f"missing mask for seq_ix={seq_ix}")
        table = self.parquet.read_row_group(self.groups[seq_ix])
        steps = table["step_in_seq"].to_numpy()
        if not np.array_equal(np.sort(steps), np.arange(SEQUENCE_LENGTH)):
            raise ValueError("mask has duplicate, missing or extra step keys")
        mask = table["is_scored"].to_numpy()
        if mask.dtype != np.bool_:
            raise ValueError("is_scored must be boolean")
        mask = mask[np.argsort(steps)]
        if mask[:WARMUP].any():
            raise ValueError("mask cannot select warm-up rows")
        return mask
