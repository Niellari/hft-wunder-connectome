"""Trainable causal GRU; unrelated to the undisclosed baseline training recipe."""

import logging
from collections.abc import Iterable
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from typing import Literal, Self

import numpy as np
import torch
from torch import nn

from hft.data import datasets
from hft.data.datasets import SequenceBatch
from hft.models import training as training_module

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
        self.validation_history = []
        self._resume_state = None
        self._resume_best_weights = None
        self._checkpoint_origin = None
        self._resume_architecture = None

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

    @staticmethod
    def _mini_validation_due(
        training: TrainingConfig, train_batches_seen: int, *, initial: bool = False
    ) -> bool:
        interval = training.validation_every_batches
        return bool(
            interval
            and (initial or (train_batches_seen > 0 and train_batches_seen % interval == 0))
        )

    def _evaluate_validation(
        self,
        data,
        *,
        epoch: int,
        train_batches_seen: int,
        artifact: Path,
        scope: Literal["mini", "full", "limited"],
    ) -> dict:
        from hft.evaluation import evaluate

        snapshot = deepcopy(self)
        snapshot.fitted = True
        snapshot.network.eval()
        limit = data.max_sequences if isinstance(data, datasets.SequenceDataset) else None
        report = evaluate(
            snapshot, data, split="valid", artifact=str(artifact), max_sequences=limit
        )
        ids = (
            list(data.sequence_ids)
            if isinstance(data, datasets.SequenceDataset)
            else [int(batch.seq_ix) for batch in data]
        )
        report.update(
            scope=scope,
            epoch=epoch,
            train_batches_seen=train_batches_seen,
            validation_seq_ids=ids,
            validation_sample_batches=len(ids),
            duration_seconds=report["elapsed_seconds"],
        )
        return report

    def _save_checkpoint(
        self,
        path: Path,
        state: training_module.TrainingState,
        *,
        validation_report=None,
        full_validation_report=None,
        best_weights=None,
    ) -> None:
        from hft.models import artifacts

        artifacts.save_gru(
            self,
            path,
            training_state=state,
            best_weights=best_weights,
            validation_report=validation_report,
            full_validation_report=full_validation_report,
        )

    def fit(
        self,
        train_data,
        *,
        val_data=None,
        training: TrainingConfig,
        checkpoint_dir: Path | None = None,
    ) -> Self:
        """Fits causal batches and saves completed-batch checkpoints after validation.

        Args:
            train_data: Re-iterable training batches; SequenceDataset for checkpoints.
            val_data: Epoch-end validation, also the source of the fixed mini sample.
            training: Training and monitoring parameters.
            checkpoint_dir: New run directory for validation checkpoints.

        Returns:
            This model with the best epoch-end validation weights.

        Raises:
            ValueError: Sources or continuation settings violate the batch contract.
            FileExistsError: The checkpoint directory already contains a run.
        """
        from hft.evaluation import evaluate

        if iter(train_data) is train_data or (val_data is not None and iter(val_data) is val_data):
            raise ValueError("training and validation sources must be re-iterable")
        resume = self._resume_state
        monitoring = training.validation_every_batches > 0
        if monitoring and (
            not isinstance(val_data, datasets.SequenceDataset) or checkpoint_dir is None
        ):
            raise ValueError("mini-validation requires val_data SequenceDataset and checkpoint_dir")
        checkpointing = checkpoint_dir is not None and val_data is not None
        if resume is not None and not checkpointing:
            raise ValueError("loaded checkpoint requires validation and a new checkpoint_dir")
        root = Path(checkpoint_dir).resolve() if checkpoint_dir is not None else None
        if resume is not None and self._checkpoint_origin is not None:
            origin = self._checkpoint_origin
            if root == origin.parent or root == origin or origin in root.parents:
                raise ValueError("continuation must use a new checkpoint directory")
        if root is not None and root.exists() and (not root.is_dir() or any(root.iterdir())):
            raise FileExistsError(f"checkpoint directory already contains a run: {root}")
        train_source = validation_source = None
        if checkpointing:
            if not isinstance(train_data, datasets.SequenceDataset):
                raise ValueError("checkpoint training requires SequenceDataset")
            train_source = training_module.describe_source(train_data)
            validation_source = training_module.describe_source(val_data)
            if not train_source["sequence_ids"]:
                raise ValueError("empty training dataset")
        if resume is not None:
            if self.architecture != self._resume_architecture:
                raise ValueError("checkpoint model architecture changed")
            training_module.check_resume_compatibility(
                resume,
                training=training,
                train_source=train_source,
                validation_source=validation_source,
            )
        monitor = None
        if monitoring:
            source = datasets.SequenceDataset(val_data.path, mask_path=val_data.mask_path)
            monitor = (
                source.select(resume.validation_seq_ids)
                if resume is not None
                else source.sample(
                    training.validation_sample_batches, training.validation_sample_seed
                )
            )
        self.fitted = False
        progress = (
            _TrainingProgress(training, emit=bool(training.log_every_sequences))
            if training.log_every_sequences or checkpointing
            else None
        )
        try:
            device = torch.device(training.device)
            if device.type == "cuda" and not torch.cuda.is_available():
                raise ValueError("requested CUDA device is unavailable")
            if resume is None:
                torch.manual_seed(training.seed)
                self.network = GRUNetwork(
                    **{k: self.architecture[k] for k in ("hidden_size", "num_layers", "dropout")}
                ).to(device)
            else:
                self.network.to(device)
        except (RuntimeError, AssertionError) as error:
            raise ValueError(f"unavailable training device: {training.device}") from error
        optimizer = torch.optim.AdamW(
            self.network.parameters(), lr=training.learning_rate, weight_decay=training.weight_decay
        )
        if resume is None:
            self.history, self.selected_epoch, self.validation_history = [], None, []
        else:
            self.history = [EpochRecord(**record) for record in deepcopy(resume.history)]
            self.selected_epoch = resume.best_epoch
            self.validation_history = deepcopy(resume.validation_history)
            progress.restore_state(resume.progress_state)
        self.resolved_config = {
            **self.resolved_config,
            "model": {"_target_": "hft.models.gru.GRUModel", **self.architecture},
            "training": asdict(training),
        }
        best_score = (
            resume.best_score
            if resume is not None and resume.best_score is not None
            else -float("inf")
        )
        best_weights = self._resume_best_weights if resume is not None else None
        train_batches_seen = resume.train_batches_seen if resume is not None else 0
        optimizer_steps = resume.optimizer_steps if resume is not None else 0
        first_epoch = resume.next_epoch if resume is not None else 1
        first_batch = resume.next_batch_index if resume is not None else 0
        self._resume_state = self._resume_best_weights = None

        def checkpoint(epoch, batch_index, *, mini_report=None, full_report=None):
            state = training_module.TrainingState(
                next_epoch=epoch,
                next_batch_index=batch_index,
                next_seq_ix=(
                    train_source["sequence_ids"][batch_index] if epoch <= training.epochs else None
                ),
                train_batches_seen=train_batches_seen,
                optimizer_steps=optimizer_steps,
                training_config=asdict(training),
                train_source=train_source,
                validation_source=validation_source,
                validation_seq_ids=list(monitor.sequence_ids) if monitor is not None else [],
                validation_sample_seed=training.validation_sample_seed,
                progress_state=progress.to_state(),
                history=[asdict(v) for v in self.history],
                validation_history=deepcopy(self.validation_history),
                best_score=best_score if self.selected_epoch is not None else None,
                best_epoch=self.selected_epoch,
            )
            self._save_checkpoint(
                root / f"batch-{train_batches_seen:010d}",
                state,
                validation_report=mini_report,
                full_validation_report=full_report,
                best_weights=best_weights if self.selected_epoch is not None else None,
            )

        try:
            for epoch in range(first_epoch, training.epochs + 1):
                self.network.train()
                start_batch = first_batch if epoch == first_epoch else 0
                if progress is not None and not (
                    resume is not None and epoch == first_epoch and start_batch > 0
                ):
                    progress.start_epoch(epoch)
                if resume is None and epoch == 1 and monitor is not None:
                    report = self._evaluate_validation(
                        monitor,
                        epoch=epoch,
                        train_batches_seen=0,
                        artifact=root / "batch-0000000000",
                        scope="mini",
                    )
                    self.validation_history.append(report)
                    progress.validation(report)
                    checkpoint(epoch, 0, mini_report=report)
                total, elements = (
                    (progress.total.loss_total, progress.total.elements)
                    if start_batch
                    else (0.0, 0)
                )
                seen = set()
                pending_mini = None
                epoch_data = train_data.iter_from(start_batch) if start_batch else train_data
                for batch_index, batch in enumerate(epoch_data, start=start_batch):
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
                            optimizer_steps += 1
                            count = int(selected.sum()) * 2
                            loss_value = float(loss.detach())
                            total += loss_value * count
                            elements += count
                            if progress is not None:
                                progress.add_step(loss_value, count, float(gradient_norm))
                        hidden = hidden.detach()
                    if progress is not None:
                        progress.add_sequence(batch, predictions)
                    train_batches_seen += 1
                    pending_mini = None
                    if monitor is not None and self._mini_validation_due(
                        training, train_batches_seen
                    ):
                        pending_mini = self._evaluate_validation(
                            monitor,
                            epoch=epoch,
                            train_batches_seen=train_batches_seen,
                            artifact=root / f"batch-{train_batches_seen:010d}",
                            scope="mini",
                        )
                        self.validation_history.append(pending_mini)
                        progress.validation(pending_mini)
                    last_batch = checkpointing and batch_index + 1 == len(
                        train_source["sequence_ids"]
                    )
                    if pending_mini is not None and not last_batch:
                        checkpoint(epoch, batch_index + 1, mini_report=pending_mini)
                if not elements:
                    raise ValueError("empty training dataset or no training targets")
                if progress is not None:
                    progress.finish_interval()
                self.fitted = True
                report = None
                if val_data is not None:
                    if checkpointing:
                        limited = getattr(val_data, "max_sequences", None) is not None
                        report = self._evaluate_validation(
                            val_data,
                            epoch=epoch,
                            train_batches_seen=train_batches_seen,
                            artifact=root / f"batch-{train_batches_seen:010d}",
                            scope="limited" if limited else "full",
                        )
                        progress.validation(report)
                    else:
                        report = evaluate(self, val_data, split="valid")
                self.history.append(EpochRecord(epoch, total / elements, report))
                if report is None or report["weighted_pearson"] > best_score:
                    best_score = report["weighted_pearson"] if report else best_score
                    best_weights = {
                        k: v.detach().cpu().clone() for k, v in self.network.state_dict().items()
                    }
                    self.selected_epoch = epoch
                if progress is not None:
                    progress.finish_epoch(report, self.selected_epoch)
                if checkpointing:
                    checkpoint(epoch + 1, 0, mini_report=pending_mini, full_report=report)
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
