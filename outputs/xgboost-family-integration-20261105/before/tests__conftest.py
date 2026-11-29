from io import StringIO

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from hft.utils import FEATURE_COLUMNS


@pytest.fixture
def log_output():
    """Captures actual Loguru output without replacing application handlers."""
    from loguru import logger

    output = StringIO()
    handler = logger.add(output, format="{message}", level="INFO")
    try:
        yield output
    finally:
        logger.remove(handler)


@pytest.fixture
def write_sequences(tmp_path):
    def write(name="data.parquet", *, ids=(11, 22), scored=True, change=None):
        path = tmp_path / name
        writer = None
        try:
            for seq in ids:
                steps = np.arange(20_000, dtype=np.int32)
                columns = {
                    "seq_ix": np.full(20_000, seq, np.int32),
                    "step_in_seq": steps,
                    "need_prediction": steps >= 99,
                }
                if scored:
                    columns["is_scored"] = (steps >= 99) & (steps % 3 == 0)
                for i, feature in enumerate(reversed(FEATURE_COLUMNS)):
                    columns[feature] = np.full(20_000, i / 112, np.float32)
                columns["t0"] = np.sin(steps / 150).astype(np.float32) + seq / 20
                columns["t1"] = np.cos(steps / 90).astype(np.float32) - seq / 20
                if change:
                    change(columns)
                table = pa.table(columns)
                if writer is None:
                    writer = pq.ParquetWriter(path, table.schema)
                writer.write_table(table, row_group_size=20_000)
        finally:
            if writer:
                writer.close()
        return path

    return write


@pytest.fixture
def write_sequence_index(tmp_path):
    def write(name="index.parquet", *, ids=range(60), statistics=True):
        path = tmp_path / name
        with pq.ParquetWriter(
            path, pa.schema([("seq_ix", pa.int32())]), write_statistics=statistics
        ) as writer:
            for seq in ids:
                writer.write_table(
                    pa.table({"seq_ix": np.full(20_000, seq, np.int32)}),
                    row_group_size=20_000,
                )
        return path

    return write
