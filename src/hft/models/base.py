from abc import ABC, abstractmethod
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Self

import numpy as np

from hft.data.datasets import SequenceBatch

if TYPE_CHECKING:
    from .training import TrainingConfig


class BasePredictor(ABC):
    @abstractmethod
    def reset(self) -> None: ...

    @abstractmethod
    def predict_step(self, features: np.ndarray) -> np.ndarray: ...


@dataclass(frozen=True)
class PredictionBatch:
    sequence: SequenceBatch
    predictions: np.ndarray

    @property
    def seq_ix(self):
        return self.sequence.seq_ix

    @property
    def steps(self):
        return self.sequence.steps


class BaseModel(ABC):
    @abstractmethod
    def fit(
        self,
        train_data: Iterable[SequenceBatch],
        *,
        val_data: Iterable[SequenceBatch] | None = None,
        training: "TrainingConfig",
        checkpoint_dir: Path | None = None,
    ) -> Self: ...

    def predict(self, data: Iterable[SequenceBatch]) -> Iterator[PredictionBatch]:
        predictor = self.create_predictor()
        seen = set()
        for batch in data:
            batch.validate()
            if batch.seq_ix in seen:
                raise ValueError("duplicate sequence ID")
            seen.add(batch.seq_ix)
            predictor.reset()
            predictions = np.empty((len(batch.steps), 2), dtype=np.float32)
            for step, features in enumerate(batch.features):
                value = np.asarray(predictor.predict_step(features), dtype=np.float32)
                if value.shape != (2,) or not np.isfinite(value).all():
                    raise ValueError("predict_step must return two finite values")
                predictions[step] = value
            yield PredictionBatch(batch, predictions)

    @abstractmethod
    def create_predictor(self) -> BasePredictor: ...

    @abstractmethod
    def save(self, path: Path) -> None: ...

    @classmethod
    @abstractmethod
    def load(cls, path: Path) -> Self: ...
