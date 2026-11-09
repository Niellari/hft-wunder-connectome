"""The lag adapter must never expose a current or previous-batch label."""

import numpy as np
from participants.nikita.scripts.target_lag import LaggedDataset

from hft.data.datasets import SequenceBatch
from hft.utils import FEATURE_COLUMNS, SEQUENCE_LENGTH, WARMUP


def _batch(seq_ix, first_target):
    steps = np.arange(SEQUENCE_LENGTH)
    targets = np.zeros((SEQUENCE_LENGTH, 2), dtype=np.float32)
    targets[0] = first_target
    targets[1] = [3.0, 4.0]
    return SequenceBatch(
        seq_ix=seq_ix,
        steps=steps,
        features=np.zeros((SEQUENCE_LENGTH, 112), dtype=np.float32),
        targets=targets,
        need_prediction=steps >= WARMUP,
        is_scored=None,
        feature_columns=tuple(FEATURE_COLUMNS),
    )


def test_lagged_dataset_uses_only_previous_target_within_each_batch():
    source = [_batch(10, [1.0, 2.0]), _batch(20, [7.0, 8.0])]

    result = list(LaggedDataset(source))

    assert len(result) == 2
    for batch, original in zip(result, source, strict=True):
        assert batch.features.shape == (SEQUENCE_LENGTH, 114)
        np.testing.assert_array_equal(batch.features[0, -2:], [0.0, 0.0])
        np.testing.assert_array_equal(batch.features[1, -2:], original.targets[0])
        np.testing.assert_array_equal(batch.features[2, -2:], original.targets[1])
        np.testing.assert_array_equal(batch.features[:, :112], original.features)
        assert batch.feature_columns[-2:] == ("t0_lag1", "t1_lag1")
        batch.validate()
