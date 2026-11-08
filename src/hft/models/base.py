import random
from abc import ABC, abstractmethod
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, Self

import numpy as np
import torch

from hft.data.datasets import SequenceBatch
from hft.utils import FEATURE_COLUMNS

if TYPE_CHECKING:
    from .boosting import BoostingTrainingConfig
    from .training import BatchTrainingResult, TrainingConfig


@contextmanager
def _preserve_rng(device: str | torch.device = "cpu"):
    """Restores caller RNG streams even when snapshot inference raises."""
    numpy_rng, python_rng = np.random.get_state(), random.getstate()
    target = torch.device(device)
    devices = (
        list(range(torch.cuda.device_count()))
        if torch.cuda.is_initialized() or target.type == "cuda"
        else []
    )
    try:
        with torch.random.fork_rng(devices=devices):
            yield
    finally:
        np.random.set_state(numpy_rng)
        random.setstate(python_rng)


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
        training: "TrainingConfig | BoostingTrainingConfig",
        checkpoint_dir: Path | None = None,
    ) -> Self: ...

    def validate_batch(self, batch: SequenceBatch) -> None:
        """Validates the data consumed by the shared prediction loop."""
        batch.validate()

    def predict(self, data: Iterable[SequenceBatch]) -> Iterator[PredictionBatch]:
        predictor = self.create_predictor()
        seen = set()
        for batch in data:
            self.validate_batch(batch)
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


class PyTorchModel(BaseModel):
    """Shares training and persistence while subclasses define their batch recipe."""

    registry: ClassVar[dict[str, type["PyTorchModel"]]] = {}
    model_kind: ClassVar[str]

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        kind = cls.__dict__.get("model_kind")
        if kind is not None:
            if not isinstance(kind, str) or not kind or kind in cls.registry:
                raise ValueError(f"invalid or duplicate model kind: {kind}")
            cls.registry[kind] = cls

    def __init__(self, network: torch.nn.Module, architecture: dict):
        self.network = network
        self.architecture = dict(architecture)
        self.input_size = self.architecture.get("input_size", len(FEATURE_COLUMNS))
        self.feature_columns = None
        self.fitted = False
        self.history = []
        self.selected_epoch = None
        self.resolved_config = {"model": self.architecture}
        self.validation_history = []
        self.train_history = []
        self.stage_id = "legacy"
        self.provenance = {}
        self._resume_state = None
        self._resume_payload = None
        self._training_payload = None
        self._resume_best_weights = None
        self._checkpoint_origin = None
        self._resume_architecture = None

    def validate_input_schema(self, input_size: int, feature_columns=None) -> None:
        """Rejects incompatible external inputs before changing model weights."""
        if input_size != self.input_size:
            raise ValueError(f"expected {self.input_size} input features, received {input_size}")
        if self.feature_columns is not None and feature_columns is not None:
            if tuple(feature_columns) != self.feature_columns:
                raise ValueError("feature column order differs from the model schema")

    def validate_batch(self, batch: SequenceBatch) -> None:
        """Checks finite values, input width and available column names."""
        batch.validate()
        self.validate_input_schema(batch.features.shape[1], batch.feature_columns)

    def reset_parameters(self, seed: int) -> None:
        """Resets standard layers without replacing the network or parameter objects.

        Subclasses with custom standalone parameters can override this initializer.
        Continuation never calls it.
        """
        torch.manual_seed(seed)
        for module in self.network.modules():
            reset = getattr(module, "reset_parameters", None)
            if callable(reset):
                reset()

    def _predict_recurrent(
        self, data: Iterable[SequenceBatch], *, chunk_length: int = 512
    ) -> Iterator[PredictionBatch]:
        """Predicts complete batches on the network's device using an independent snapshot."""
        if not self.fitted:
            raise ValueError("fit or load the model before prediction")
        device = next(self.network.parameters()).device
        # Reapply placement so copied RNN layers rebuild contiguous CUDA weights.
        network = deepcopy(self.network).to(device).eval()
        seen = set()
        for batch in data:
            self.validate_batch(batch)
            if batch.seq_ix in seen:
                raise ValueError("duplicate sequence ID")
            seen.add(batch.seq_ix)
            state = network.initial_state(1)
            predictions = np.empty((len(batch.steps), 2), np.float32)
            with torch.inference_mode():
                for start in range(0, len(batch.steps), chunk_length):
                    features = torch.from_numpy(
                        batch.features[start : start + chunk_length].copy()
                    )[None].to(device)
                    output, state = network(features, state)
                    predictions[start : start + len(features[0])] = output[0].cpu().numpy()
            if not np.isfinite(predictions).all():
                raise ValueError("model produced nonfinite predictions")
            yield PredictionBatch(batch, predictions)

    def predict_on_device(
        self,
        data: Iterable[SequenceBatch],
        *,
        device: str | torch.device,
        batch_size: int = 1,
        chunk_length: int = 512,
    ) -> Iterator[PredictionBatch]:
        """Predicts groups of batches using an isolated network snapshot.

        Each batch starts with independent state and includes all warmup rows.
        Results are copied to CPU after a group of batches. Caller RNG streams,
        autograd context and the live network are unchanged at every yield.

        Args:
            data: Batches in the required output order.
            device: Device used by the snapshot.
            batch_size: Maximum number of batches processed together.
            chunk_length: Number of rows processed per forward call.
        """
        if not self.fitted:
            raise ValueError("fit or load the model before prediction")
        for name, value in (("batch_size", batch_size), ("chunk_length", chunk_length)):
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        device = torch.device(device)
        with _preserve_rng(device):
            network = deepcopy(self.network).to(device).eval()
            source = iter(data)
        seen = set()
        while True:
            with _preserve_rng(device):
                batches = tuple(islice(source, batch_size))
                if not batches:
                    break
                for batch in batches:
                    self.validate_batch(batch)
                    if batch.seq_ix in seen:
                        raise ValueError("duplicate sequence ID")
                    seen.add(batch.seq_ix)
                with torch.inference_mode():
                    features = torch.from_numpy(np.stack([b.features for b in batches])).to(device)
                    state = network.initial_state(len(batches))
                    predictions = torch.empty(
                        len(batches), features.shape[1], 2, device=device, dtype=torch.float32
                    )
                    for start in range(0, features.shape[1], chunk_length):
                        stop = min(start + chunk_length, features.shape[1])
                        output, state = network(features[:, start:stop], state)
                        if output.shape != (len(batches), stop - start, 2):
                            raise ValueError("model must return two predictions per row")
                        predictions[:, start:stop] = output
                    values = predictions.cpu().numpy()
                if not np.isfinite(values).all():
                    raise ValueError("model produced nonfinite predictions")
            for batch, predictions in zip(batches, values, strict=True):
                yield PredictionBatch(batch, predictions)

    def fit(
        self,
        train_data: Iterable[SequenceBatch],
        *,
        val_data: Iterable[SequenceBatch] | None = None,
        training: "TrainingConfig",
        checkpoint_dir: Path | None = None,
    ) -> Self:
        from .training import fit

        return fit(
            self, train_data, val_data=val_data, training=training, checkpoint_dir=checkpoint_dir
        )

    @abstractmethod
    def fit_batch(
        self,
        batches: tuple[SequenceBatch, ...],
        *,
        optimizer: torch.optim.Optimizer,
        training: "TrainingConfig",
        collect_predictions: bool = True,
        epoch: int = 0,
    ) -> "BatchTrainingResult":
        """Trains a group of complete batches and returns their observations.

        Returned statistics describe the actual optimizer updates; a recipe
        need not follow the recurrent helper's one-update-per-chunk schedule.
        """
        ...

    def _save_checkpoint(self, path, state, **reports) -> None:
        from .artifacts import save_model

        save_model(self, Path(path), training_state=state, **reports)

    def save(self, path: Path) -> None:
        from .artifacts import save_model

        if not self.fitted:
            raise ValueError("fit or load the model before saving")
        save_model(self, Path(path))

    @classmethod
    def load(cls, path: Path) -> Self:
        from .artifacts import load_model

        model = load_model(Path(path))
        if not isinstance(model, cls):
            raise ValueError("artifact model kind does not match requested class")
        return model
