import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest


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
