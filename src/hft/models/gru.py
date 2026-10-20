"""Trainable causal GRU; unrelated to the undisclosed baseline training recipe."""

from collections.abc import Iterable
from copy import deepcopy

import numpy as np
import torch
from torch import nn

from hft.data.datasets import SequenceBatch
from hft.utils import FEATURE_COLUMNS

from .base import BasePredictor, PredictionBatch, PyTorchModel
from .training import _clip_grad_norm_float64_ as _clip_grad_norm_float64_
from .training import fit_recurrent_batch


class GRUNetwork(nn.Module):
    def __init__(self, hidden_size=128, num_layers=2, dropout=0.0, input_size=None):
        super().__init__()
        input_size = len(FEATURE_COLUMNS) if input_size is None else input_size
        for name, value in (
            ("hidden_size", hidden_size),
            ("num_layers", num_layers),
            ("input_size", input_size),
        ):
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if (
            not isinstance(dropout, (float, int))
            or isinstance(dropout, bool)
            or not 0 <= dropout < 1
        ):
            raise ValueError("dropout must be in [0, 1)")
        if num_layers == 1 and dropout:
            raise ValueError("GRU dropout requires at least two layers")
        self.hidden_size, self.num_layers = hidden_size, num_layers
        self.input_size = input_size
        self.gru = nn.GRU(input_size, hidden_size, num_layers, batch_first=True, dropout=dropout)
        self.head = nn.Linear(hidden_size, 2)

    def initial_state(self, batch_size: int) -> torch.Tensor:
        """Creates independent states for the batched recurrent streams."""
        return next(self.parameters()).new_zeros(self.num_layers, batch_size, self.hidden_size)

    def detach_state(self, state: torch.Tensor) -> torch.Tensor:
        """Keeps context values while truncating the backward graph."""
        return state.detach()

    def forward(self, features, hidden):
        output, next_hidden = self.gru(features, hidden)
        return self.head(output), next_hidden


class GRUPredictor(BasePredictor):
    def __init__(self, network: GRUNetwork):
        self.network = deepcopy(network).cpu().eval()
        self.reset()

    def reset(self):
        self.hidden = self.network.initial_state(1)

    def predict_step(self, features):
        features = np.asarray(features, dtype=np.float32)
        if features.shape != (self.network.input_size,) or not np.isfinite(features).all():
            raise ValueError(f"expected {self.network.input_size} finite features")
        with torch.inference_mode():
            output, hidden = self.network(
                torch.from_numpy(features.copy()).reshape(1, 1, self.network.input_size),
                self.hidden,
            )
        value = output[0, 0].numpy().copy()
        if not np.isfinite(value).all() or not torch.isfinite(hidden).all():
            raise ValueError("nonfinite model output or hidden state")
        self.hidden = hidden
        return value


class GRUModel(PyTorchModel):
    model_kind = "gru"

    def __init__(self, hidden_size=128, num_layers=2, dropout=0.0, input_size=None, output_size=2):
        input_size = len(FEATURE_COLUMNS) if input_size is None else input_size
        if output_size != 2:
            raise ValueError("Connectome requires two outputs")
        architecture = dict(
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
            input_size=input_size,
            output_size=output_size,
        )
        super().__init__(GRUNetwork(hidden_size, num_layers, dropout, input_size), architecture)

    def create_predictor(self):
        if not self.fitted:
            raise ValueError("fit or load the model before prediction")
        return GRUPredictor(self.network)

    def predict(self, data: Iterable[SequenceBatch]):
        runtime = self.create_predictor()
        seen = set()
        for batch in data:
            self.validate_batch(batch)
            if batch.seq_ix in seen:
                raise ValueError("duplicate sequence ID")
            seen.add(batch.seq_ix)
            runtime.reset()
            predictions = np.empty((len(batch.steps), 2), np.float32)
            with torch.inference_mode():
                for start in range(0, len(batch.steps), 512):
                    features = torch.from_numpy(batch.features[start : start + 512].copy())[None]
                    output, runtime.hidden = runtime.network(features, runtime.hidden)
                    predictions[start : start + len(features[0])] = output[0].numpy()
            if not np.isfinite(predictions).all():
                raise ValueError("model produced nonfinite predictions")
            yield PredictionBatch(batch, predictions)

    def fit_batch(self, batches, *, optimizer, training, collect_predictions=True, epoch=0):
        return fit_recurrent_batch(
            self.network,
            batches,
            optimizer=optimizer,
            training=training,
            collect_predictions=collect_predictions,
            epoch=epoch,
        )
