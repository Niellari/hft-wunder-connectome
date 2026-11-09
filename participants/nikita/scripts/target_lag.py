"""Offline true-target lag adapter for the GRU ablation."""

from collections.abc import Iterable, Iterator
from dataclasses import replace

import numpy as np

from hft.data.datasets import SequenceBatch
from hft.utils import FEATURE_COLUMNS

LAGGED_COLUMNS = (*FEATURE_COLUMNS, "t0_lag1", "t1_lag1")


class LaggedDataset:
    """Re-iterable view that prepends no information from future or other batches."""

    def __init__(self, source: Iterable[SequenceBatch]):
        if iter(source) is source:
            raise ValueError("source must be re-iterable")
        self.source = source

    def __iter__(self) -> Iterator[SequenceBatch]:
        for batch in self.source:
            batch.validate()
            if batch.targets is None or batch.features.shape[1] != len(FEATURE_COLUMNS):
                raise ValueError("true-target lag requires 112 features and two targets")
            if batch.feature_columns is not None and tuple(batch.feature_columns) != tuple(
                FEATURE_COLUMNS
            ):
                raise ValueError("true-target lag requires canonical feature order")
            lag = np.zeros_like(batch.targets)
            lag[1:] = batch.targets[:-1]
            features = np.concatenate((batch.features, lag), axis=1)
            yield replace(batch, features=features, feature_columns=LAGGED_COLUMNS)
