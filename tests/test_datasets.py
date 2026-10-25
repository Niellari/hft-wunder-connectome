import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest


def test_selected_view_preserves_feature_schema(write_sequences):
    # Arrange
    from hft.data import SequenceDataset
    from hft.utils import FEATURE_COLUMNS

    columns = tuple(FEATURE_COLUMNS[:3])
    data = SequenceDataset(write_sequences(), feature_columns=columns)

    # Act
    selected = data.select([22])
    batch = next(iter(selected))

    # Assert
    assert selected.feature_columns == columns
    assert batch.feature_columns == columns
    assert batch.features.shape == (20000, 3)
    assert data.describe()["feature_columns"] == list(columns)


def test_feature_column_order_is_checked(write_sequences):
    # Arrange
    from hft.data import SequenceDataset
    from hft.models import GRUModel

    model = GRUModel(hidden_size=2, num_layers=1, input_size=3)
    from hft.utils import FEATURE_COLUMNS

    model.feature_columns = tuple(FEATURE_COLUMNS[:3])
    columns = (FEATURE_COLUMNS[1], FEATURE_COLUMNS[0], FEATURE_COLUMNS[2])
    batch = next(iter(SequenceDataset(write_sequences(), feature_columns=columns)))

    # Act / Assert
    with pytest.raises(ValueError, match="feature"):
        model.validate_batch(batch)


def test_in_memory_schema_error_preserves_weights(write_sequences):
    # Arrange
    import torch

    from hft.data import SequenceDataset
    from hft.models import GRUModel, TrainingConfig
    from hft.utils import FEATURE_COLUMNS

    batch = next(
        iter(SequenceDataset(write_sequences(ids=(11,)), feature_columns=FEATURE_COLUMNS[:3]))
    )
    model = GRUModel(hidden_size=2, num_layers=1, input_size=7)
    before = {name: value.clone() for name, value in model.network.state_dict().items()}

    # Act / Assert
    with pytest.raises(ValueError, match="feature"):
        model.fit([batch], training=TrainingConfig(log_every_sequences=0))
    for name, value in before.items():
        torch.testing.assert_close(model.network.state_dict()[name], value, rtol=0, atol=0)


def test_named_feature_order_and_reiteration(write_sequences):
    from hft.data.datasets import SequenceDataset

    data = SequenceDataset(write_sequences(), max_sequences=1)
    first, second = list(data), list(data)
    assert len(first) == 1
    assert first[0].features.shape == (20_000, 112)
    assert first[0].features.dtype == np.float32
    assert first[0].features[0, 0] == np.float32(111 / 112)
    np.testing.assert_array_equal(first[0].features, second[0].features)


@pytest.mark.parametrize("fault", ["missing", "steps", "need", "nan", "short"])
def test_bad_sequence_fails(write_sequences, fault):
    from hft.data.datasets import SequenceDataset

    def change(c):
        if fault == "missing":
            del c["i0_p0"]
        elif fault == "steps":
            c["step_in_seq"][5] = 4
        elif fault == "need":
            c["need_prediction"][0] = True
        elif fault == "nan":
            c["i0_p0"][0] = np.nan
        else:
            for key in c:
                c[key] = c[key][:-1]

    with pytest.raises(ValueError):
        list(SequenceDataset(write_sequences(ids=(11,), change=change)))


def test_duplicate_ids_fail(write_sequences):
    from hft.data.datasets import SequenceDataset

    with pytest.raises(ValueError, match="duplicate"):
        list(SequenceDataset(write_sequences(ids=(11, 11))))


@pytest.mark.parametrize("fault", [None, "duplicate", "missing", "extra", "warmup"])
def test_external_mask_key_alignment(write_sequences, tmp_path, fault):
    from hft.data.datasets import SequenceDataset

    data_path = write_sequences(ids=(11,), scored=False)
    steps = np.arange(19_999, -1, -1, dtype=np.int32)
    if fault == "duplicate":
        steps[0] = steps[1]
    elif fault == "missing":
        steps = steps[:-1]
    elif fault == "extra":
        steps[0] = 20_000
    mask = (steps >= 99) & (steps % 3 == 0)
    if fault == "warmup":
        mask[-1] = True
    path = tmp_path / "mask.parquet"
    pq.write_table(
        pa.table({"seq_ix": np.full(len(steps), 11), "step_in_seq": steps, "is_scored": mask}), path
    )
    if fault:
        with pytest.raises(ValueError):
            list(SequenceDataset(data_path, mask_path=path))
    else:
        batch = next(iter(SequenceDataset(data_path, mask_path=path)))
        np.testing.assert_array_equal(
            batch.is_scored, (np.arange(20_000) >= 99) & (np.arange(20_000) % 3 == 0)
        )


def test_embedded_mask_mismatch_fails(write_sequences, tmp_path):
    from hft.data.datasets import SequenceDataset

    path = write_sequences(ids=(11,))
    table = pq.read_table(path, columns=["seq_ix", "step_in_seq", "is_scored"])
    table = table.set_column(2, "is_scored", pa.array(np.zeros(20_000, dtype=bool)))
    mask = tmp_path / "mask.parquet"
    pq.write_table(table, mask)
    with pytest.raises(ValueError, match="mask"):
        list(SequenceDataset(path, mask_path=mask))


@pytest.mark.parametrize("num_workers", [0, 2])
def test_loader_preserves_selected_file_order_and_cursor(write_sequences, num_workers):
    # Arrange
    import torch

    from hft.data.datasets import SequenceBatch, SequenceDataset

    data = SequenceDataset(write_sequences(ids=(33, 11, 22))).select([22, 33, 11])
    rng = torch.get_rng_state()

    # Act
    batches = list(data.loader(start_batch=1, num_workers=num_workers, prefetch_factor=1))

    # Assert
    assert all(isinstance(batch, SequenceBatch) for batch in batches)
    assert [batch.seq_ix for batch in batches] == [11, 22]
    assert torch.equal(torch.get_rng_state(), rng)
    np.testing.assert_array_equal(batches[0].features, list(data.iter_from(1))[0].features)


def test_loader_reuses_parquet_reader_and_index_for_adjacent_batches(write_sequences, monkeypatch):
    # Arrange
    from hft.data.datasets import SequenceDataset

    data = SequenceDataset(write_sequences(ids=(33, 11, 22)))
    original_parquet_file = pq.ParquetFile
    original_groups = SequenceDataset.groups
    opened = []
    group_calls = 0

    def tracked_parquet_file(*args, **kwargs):
        opened.append(args[0])
        return original_parquet_file(*args, **kwargs)

    def tracked_groups(dataset):
        nonlocal group_calls
        group_calls += 1
        return original_groups(dataset)

    monkeypatch.setattr(pq, "ParquetFile", tracked_parquet_file)
    monkeypatch.setattr(SequenceDataset, "groups", tracked_groups)

    # Act
    batches = list(data.loader(num_workers=0))

    # Assert
    assert [batch.seq_ix for batch in batches] == [33, 11, 22]
    assert len(opened) <= 2  # One index read and one reader for all batches.
    assert group_calls <= 3  # Loader setup and one worker check, never per batch.


def test_loader_closes_workers_on_early_finish(write_sequences):
    # Arrange
    import multiprocessing

    from hft.data.datasets import SequenceDataset

    existing = {process.pid for process in multiprocessing.active_children()}
    data = SequenceDataset(write_sequences(ids=(33, 11, 22)))
    iterator = data.loader(num_workers=2, prefetch_factor=1)

    # Act
    assert next(iterator).seq_ix == 33
    workers = {process.pid for process in multiprocessing.active_children()} - existing
    iterator.close()

    # Assert
    assert workers
    assert not workers.intersection(process.pid for process in multiprocessing.active_children())


def test_loader_propagates_worker_read_errors(write_sequences):
    # Arrange
    from hft.data.datasets import SequenceDataset

    def corrupt(columns):
        columns["need_prediction"][0] = True

    data = SequenceDataset(write_sequences(ids=(11,), change=corrupt))

    # Act / Assert
    with pytest.raises(ValueError, match="warm-up"):
        list(data.loader(num_workers=1))


def test_loader_cursor_does_not_read_skipped_features(write_sequences):
    # Arrange
    from hft.data.datasets import SequenceDataset

    def corrupt_first(columns):
        if columns["seq_ix"][0] == 33:
            columns["i0_p0"][0] = np.nan

    data = SequenceDataset(write_sequences(ids=(33, 11), change=corrupt_first))

    # Act
    batches = list(data.loader(start_batch=1))

    # Assert
    assert [batch.seq_ix for batch in batches] == [11]


@pytest.mark.parametrize(
    "options", [{"start_batch": -1}, {"num_workers": -1}, {"prefetch_factor": 0}]
)
def test_loader_rejects_invalid_options(write_sequences, options):
    # Arrange
    from hft.data.datasets import SequenceDataset

    data = SequenceDataset(write_sequences(ids=(11,)))

    # Act / Assert
    with pytest.raises(ValueError):
        list(data.loader(**options))


def test_loader_checks_external_mask_has_no_extra_batches(write_sequences, tmp_path):
    # Arrange
    from hft.data.datasets import SequenceDataset

    path = write_sequences(ids=(11,), scored=False)
    steps = np.tile(np.arange(20_000), 2)
    masks = tmp_path / "extra-mask.parquet"
    pq.write_table(
        pa.table(
            {
                "seq_ix": np.repeat([11, 22], 20_000),
                "step_in_seq": steps,
                "is_scored": (steps >= 99) & (steps % 3 == 0),
            }
        ),
        masks,
        row_group_size=20_000,
    )
    data = SequenceDataset(path, mask_path=masks)

    # Act / Assert
    with pytest.raises(ValueError, match="keys do not match"):
        list(data.loader())
