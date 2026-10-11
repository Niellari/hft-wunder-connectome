"""Trainable causal GRU; unrelated to the undisclosed baseline training recipe."""

import logging
from collections.abc import Iterable
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch import nn

from hft.data.datasets import SequenceBatch

from .base import BaseModel, BasePredictor, PredictionBatch
from .progress import _TrainingProgress
from .training import EpochRecord, TrainingConfig

_logger = logging.getLogger(__name__)


@torch.no_grad()
def _clip_grad_norm_float64_(parameters: Iterable[nn.Parameter], max_norm: float) -> torch.Tensor:
    """Clip dense GRU gradients without overflowing a float32 L2 norm."""
    gradients = [parameter.grad for parameter in parameters if parameter.grad is not None]
    if not gradients:
        return torch.tensor(0.0, dtype=torch.float64)
    first_device = gradients[0].device
    norms = [
        torch.linalg.vector_norm(gradient.to(dtype=torch.float64)).to(first_device)
        for gradient in gradients
    ]
    total_norm = torch.linalg.vector_norm(torch.stack(norms))
    if not torch.isfinite(total_norm):
        raise RuntimeError("The total gradient norm is non-finite, so it cannot be clipped")
    coefficient = (max_norm / (total_norm + 1e-6)).clamp(max=1.0)
    if coefficient < 1:
        for gradient in gradients:
            # Keep the coefficient in float64 as well, including for very small scales.
            scaled = gradient.to(dtype=torch.float64) * coefficient.to(gradient.device)
            gradient.copy_(scaled)
    return total_norm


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


class GRUModel(BaseModel):
    def __init__(self, hidden_size=128, num_layers=2, dropout=0.0, input_size=112, output_size=2):
        if input_size != 112 or output_size != 2:
            raise ValueError("Connectome requires 112 inputs and two outputs")
        self.architecture = dict(
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
            input_size=input_size,
            output_size=output_size,
        )
        self.network = GRUNetwork(hidden_size, num_layers, dropout)
        self.fitted = False
        self.history = []
        self.selected_epoch = None
        self.resolved_config = {"model": self.architecture}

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

    def fit(self, train_data, *, val_data=None, training: TrainingConfig):
        from hft.evaluation import evaluate

        self.fitted = False
        progress = _TrainingProgress(training) if training.log_every_sequences else None
        if iter(train_data) is train_data or (val_data is not None and iter(val_data) is val_data):
            raise ValueError("training and validation sources must be re-iterable")
        try:
            device = torch.device(training.device)
            if device.type == "cuda" and not torch.cuda.is_available():
                raise ValueError("requested CUDA device is unavailable")
            torch.manual_seed(training.seed)
            self.network = GRUNetwork(
                **{k: self.architecture[k] for k in ("hidden_size", "num_layers", "dropout")}
            ).to(device)
        except (RuntimeError, AssertionError) as error:
            raise ValueError(f"unavailable training device: {training.device}") from error
        optimizer = torch.optim.AdamW(
            self.network.parameters(), lr=training.learning_rate, weight_decay=training.weight_decay
        )
        self.history, self.selected_epoch = [], None
        self.resolved_config = {"model": self.architecture, "training": asdict(training)}
        best_score, best_weights = -float("inf"), None
        try:
            for epoch in range(1, training.epochs + 1):
                self.network.train()
                if progress is not None:
                    progress.start_epoch(epoch)
                total, elements = 0.0, 0
                seen = set()
                for batch in train_data:
                    batch.validate()
                    if batch.seq_ix in seen:
                        raise ValueError("duplicate training sequence ID")
                    seen.add(batch.seq_ix)
                    if batch.targets is None:
                        raise ValueError("training requires targets")
                    predictions = (
                        np.empty(batch.targets.shape, np.float32) if progress is not None else None
                    )
                    hidden = torch.zeros(
                        self.network.num_layers, 1, self.network.hidden_size, device=device
                    )
                    for start in range(0, len(batch.steps), training.chunk_length):
                        stop = min(start + training.chunk_length, len(batch.steps))
                        x = torch.from_numpy(batch.features[start:stop].copy())[None].to(device)
                        output, hidden = self.network(x, hidden)
                        if progress is not None:
                            predictions[start:stop] = output[0].detach().cpu().numpy()
                        selected = torch.from_numpy(batch.need_prediction[start:stop].copy()).to(
                            device
                        )
                        if selected.any():
                            target = torch.from_numpy(batch.targets[start:stop].copy()).to(device)
                            loss = (output[0, selected] - target[selected]).square().mean()
                            if not torch.isfinite(loss):
                                raise ValueError("nonfinite training loss")
                            optimizer.zero_grad(set_to_none=True)
                            loss.backward()
                            gradient_norm = _clip_grad_norm_float64_(
                                self.network.parameters(), training.gradient_clip
                            )
                            if _logger.isEnabledFor(logging.DEBUG):
                                _logger.debug(
                                    "GRU chunk: epoch=%d seq_ix=%d start=%d stop=%d "
                                    "loss=%.6g grad_norm=%.6g",
                                    epoch,
                                    batch.seq_ix,
                                    start,
                                    stop,
                                    float(loss.detach()),
                                    float(gradient_norm),
                                )
                            optimizer.step()
                            count = int(selected.sum()) * 2
                            loss_value = float(loss.detach())
                            total += loss_value * count
                            elements += count
                            if progress is not None:
                                progress.add_step(loss_value, count, float(gradient_norm))
                        hidden = hidden.detach()
                    if progress is not None:
                        progress.add_sequence(batch, predictions)
                if not elements:
                    raise ValueError("empty training dataset or no training targets")
                if progress is not None:
                    progress.finish_interval()
                self.fitted = True
                report = evaluate(self, val_data, split="valid") if val_data is not None else None
                self.history.append(EpochRecord(epoch, total / elements, report))
                if report is None or report["weighted_pearson"] > best_score:
                    best_score = report["weighted_pearson"] if report else best_score
                    best_weights = {
                        k: v.detach().cpu().clone() for k, v in self.network.state_dict().items()
                    }
                    self.selected_epoch = epoch
                if progress is not None:
                    progress.finish_epoch(report, self.selected_epoch)
            self.network.cpu().load_state_dict(best_weights)
            self.network.eval()
        except Exception:
            self.fitted = False
            raise
        return self

    def save(self, path: Path):
        from .artifacts import save_gru

        if not self.fitted:
            raise ValueError("fit or load the model before saving")
        save_gru(self, Path(path))

    @classmethod
    def load(cls, path: Path):
        from .artifacts import load_model

        return load_model(Path(path))
