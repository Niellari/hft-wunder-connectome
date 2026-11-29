import numpy as np
import pyarrow.parquet as pq
import pytest

from hft.data.datasets import SequenceDataset


def test_sample_50_is_fixed(write_sequence_index):
    # Arrange
    data = SequenceDataset(write_sequence_index())
    before = np.random.get_state()

    # Act
    selected = data.sample(50, 42)
    repeated = data.sample(50, 42)
    after = np.random.get_state()

    # Assert
    assert len(selected.sequence_ids) == len(set(selected.sequence_ids)) == 50
    assert selected.sequence_ids == repeated.sequence_ids
    assert tuple(sorted(selected.sequence_ids)) == selected.sequence_ids
    assert max(selected.sequence_ids) >= 50
    np.testing.assert_array_equal(before[1], after[1])
    assert before[2:] == after[2:]


def _spy_reads(monkeypatch):
    original = pq.ParquetFile
    reads = []

    class TracedParquet:
        def __init__(self, *args, **kwargs):
            self.file = original(*args, **kwargs)

        def __getattr__(self, name):
            return getattr(self.file, name)

        def read_row_group(self, group, columns=None, **kwargs):
            reads.append((group, columns))
            return self.file.read_row_group(group, columns=columns, **kwargs)

    monkeypatch.setattr(pq, "ParquetFile", TracedParquet)
    return reads


def test_selection_reads_only_selected_features(write_sequences, monkeypatch):
    # Arrange
    data = SequenceDataset(write_sequences(ids=(11, 22, 33)))
    reads = _spy_reads(monkeypatch)

    # Act
    selected_ids = [b.seq_ix for b in data.select([33, 11])]

    # Assert
    assert selected_ids == [11, 33]
    assert [group for group, columns in reads if "step_in_seq" in columns] == [0, 2]


def test_iter_from_skips_feature_reads(write_sequences, monkeypatch):
    # Arrange
    data = SequenceDataset(write_sequences(ids=(11, 22, 33)))
    reads = _spy_reads(monkeypatch)

    # Act
    remaining_ids = [b.seq_ix for b in data.iter_from(2)]

    # Assert
    assert remaining_ids == [33]
    assert [group for group, columns in reads if "step_in_seq" in columns] == [2]
    assert data.sequence_ids == (11, 22, 33)


def test_index_without_statistics(write_sequence_index, monkeypatch):
    # Arrange
    data = SequenceDataset(write_sequence_index(ids=(0, 19, 7), statistics=False))
    reads = _spy_reads(monkeypatch)

    # Act
    first_ids = data.sequence_ids
    repeated_ids = data.sequence_ids

    # Assert
    assert first_ids == (0, 19, 7)
    assert reads == [(0, ["seq_ix"]), (1, ["seq_ix"]), (2, ["seq_ix"])]
    assert repeated_ids == first_ids
    assert len(reads) == 3


def test_selection_with_external_mask(write_sequences, tmp_path):
    # Arrange
    path = write_sequences(ids=(11, 22, 33))
    mask = tmp_path / "mask.parquet"
    pq.write_table(
        pq.read_table(path, columns=["seq_ix", "step_in_seq", "is_scored"]),
        mask,
        row_group_size=20_000,
    )

    # Act
    batch = next(iter(SequenceDataset(path, mask_path=mask).select([22])))

    # Assert
    assert batch.seq_ix == 22
    np.testing.assert_array_equal(
        batch.is_scored, (np.arange(20_000) >= 99) & (np.arange(20_000) % 3 == 0)
    )


@pytest.mark.parametrize("ids", [(11, 11), (999,), (True,)])
def test_selection_rejects_invalid_ids(write_sequences, ids):
    # Arrange
    data = SequenceDataset(write_sequences())

    # Act / Assert
    with pytest.raises(ValueError):
        data.select(ids).sequence_ids


@pytest.mark.parametrize("count,seed", [(0, 42), (61, 42), (True, 42), (1, -1), (1, True)])
def test_sample_rejects_invalid_arguments(write_sequence_index, count, seed):
    # Arrange
    data = SequenceDataset(write_sequence_index())

    # Act / Assert
    with pytest.raises(ValueError):
        data.sample(count, seed)


@pytest.mark.parametrize("start", [-1, True, 3])
def test_seek_rejects_invalid_position(write_sequences, start):
    # Arrange
    data = SequenceDataset(write_sequences())

    # Act / Assert
    with pytest.raises(ValueError):
        list(data.iter_from(start))


def test_selection_then_limit_and_source_identity(write_sequences):
    # Arrange
    data = SequenceDataset(write_sequences(ids=(11, 22, 33)), max_sequences=1)

    # Act
    selected = data.select([33, 22])
    description = data.describe()
    unlimited = SequenceDataset(data.path).describe()

    # Assert
    assert selected.sequence_ids == (22,)
    assert description["sequence_ids"] == [11]
    assert description["max_sequences"] == 1
    assert description != unlimited
