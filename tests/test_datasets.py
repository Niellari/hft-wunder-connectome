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
