"""Trainable causal GRU; unrelated to the undisclosed baseline training recipe."""

from collections.abc import Iterable
from copy import deepcopy

import numpy as np
import torch
from torch import nn

from hft.data.datasets import SequenceBatch

from .base import BasePredictor, PredictionBatch, PyTorchModel
from .training import _clip_grad_norm_float64_ as _clip_grad_norm_float64_
from .training import fit_recurrent_batch


class GRUNetwork(nn.Module):
    def __init__(self, hidden_size=128, num_layers=2, dropout=0.0):
        super().__init__()
        for name, value in (("hidden_size", hidden_size), ("num_layers", num_layers)):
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
        self.gru = nn.GRU(112, hidden_size, num_layers, batch_first=True, dropout=dropout)
        self.head = nn.Linear(hidden_size, 2)

    def forward(self, features, hidden):
        output, next_hidden = self.gru(features, hidden)
        return self.head(output), next_hidden


class GRUPredictor(BasePredictor):
    def __init__(self, network: GRUNetwork):
        self.network = deepcopy(network).cpu().eval()
        self.reset()

    def reset(self):
        self.hidden = torch.zeros(self.network.num_layers, 1, self.network.hidden_size)

    def predict_step(self, features):
        features = np.asarray(features, dtype=np.float32)
        if features.shape != (112,) or not np.isfinite(features).all():
            raise ValueError("expected 112 finite features")
        with torch.inference_mode():
            output, hidden = self.network(
                torch.from_numpy(features.copy()).reshape(1, 1, 112), self.hidden
            )
        value = output[0, 0].numpy().copy()
        if not np.isfinite(value).all() or not torch.isfinite(hidden).all():
            raise ValueError("nonfinite model output or hidden state")
        self.hidden = hidden
        return value


class GRUModel(PyTorchModel):
    model_kind = "gru"

    def __init__(self, hidden_size=128, num_layers=2, dropout=0.0, input_size=112, output_size=2):
        if input_size != 112 or output_size != 2:
            raise ValueError("Connectome requires 112 inputs and two outputs")
        architecture = dict(
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
            input_size=input_size,
            output_size=output_size,
        )
        super().__init__(GRUNetwork(hidden_size, num_layers, dropout), architecture)

    def create_predictor(self):
        if not self.fitted:
            raise ValueError("fit or load the model before prediction")
        return GRUPredictor(self.network)

    def predict(self, data: Iterable[SequenceBatch]):
        runtime = self.create_predictor()
        seen = set()
        for batch in data:
            batch.validate()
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

    def fit_batch(self, batch, *, optimizer, training, collect_predictions=True, epoch=0):
        hidden = next(self.network.parameters()).new_zeros(
            self.network.num_layers, 1, self.network.hidden_size
        )
        return fit_recurrent_batch(
            self.network,
            batch,
            optimizer=optimizer,
            training=training,
            initial_state=hidden,
            collect_predictions=collect_predictions,
            epoch=epoch,
        )
