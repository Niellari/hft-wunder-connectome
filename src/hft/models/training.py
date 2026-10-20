import hashlib
import json
import logging
from collections.abc import Iterable, Iterator, Mapping
from copy import deepcopy
from dataclasses import asdict, dataclass, field, fields
from itertools import islice
from math import isfinite
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch import nn

from hft.data.datasets import SequenceBatch, SequenceDataset
from hft.utils import SEQUENCE_LENGTH, TARGET_COLUMNS, WARMUP

if TYPE_CHECKING:
    from .base import PyTorchModel
    from .progress import TrainingStatistics

_logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TrainingConfig:
    epochs: int = 1
    chunk_length: int = 512
    batch_size: int = 1
    learning_rate: float = 0.001
    weight_decay: float = 0.0
    gradient_clip: float = 1.0
    device: str = "cpu"
    seed: int = 42
    log_every_sequences: int = 5
    validation_every_batches: int = 0
    validation_sample_batches: int = 50
    validation_sample_seed: int = 42

    def __post_init__(self):
        for name in (
            "epochs",
            "chunk_length",
            "batch_size",
            "seed",
            "log_every_sequences",
            "validation_every_batches",
            "validation_sample_batches",
            "validation_sample_seed",
        ):
            value = getattr(self, name)
            if type(value) is not int or value < (
                1
                if name in {"epochs", "chunk_length", "batch_size", "validation_sample_batches"}
                else 0
            ):
                raise ValueError(f"{name} must be an integer in the allowed range")
        for name in ("learning_rate", "weight_decay", "gradient_clip"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (float, int))
                or not isfinite(value)
                or value < 0
                or (name != "weight_decay" and value == 0)
            ):
                raise ValueError(f"invalid {name}")
        if not isinstance(self.device, str) or not self.device:
            raise ValueError("device must be a nonempty string")

    @classmethod
    def from_config(cls, config: Mapping) -> "TrainingConfig":
        return cls(**dict(config))


@dataclass(frozen=True)
class EpochRecord:
    epoch: int
    training_mse: float
    validation: dict | None = None
    optimizer_steps: int | None = None


def _integer(value, name: str, minimum: int = 0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"invalid {name}")
    return value


def describe_source(data: Iterable[SequenceBatch] | None) -> dict | None:
    """Describes file metadata or fingerprints values already held in memory."""
    if data is None:
        return None
    if isinstance(data, SequenceDataset):
        return data.describe()
    if iter(data) is data:
        raise ValueError("source must be re-iterable")
    digest = hashlib.sha256()
    ids = []
    for batch in data:
        batch.validate()
        ids.append(int(batch.seq_ix))
        for value in (batch.features, batch.targets, batch.need_prediction, batch.is_scored):
            if value is None:
                digest.update(b"none\0")
                continue
            array = np.ascontiguousarray(value)
            digest.update(json.dumps([array.dtype.str, array.shape]).encode() + b"\0")
            digest.update(memoryview(array).cast("B"))
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate source sequence ID")
    return dict(sequence_ids=ids, content_digest=digest.hexdigest())


@dataclass(frozen=True)
class TrainingState:
    """Records a completed-batch cursor and statistics for fresh-optimizer continuation."""

    next_epoch: int
    next_batch_index: int
    next_seq_ix: int | None
    train_batches_seen: int
    optimizer_steps: int
    training_config: dict
    train_source: dict
    progress_state: dict
    validation_source: dict | None = None
    validation_seq_ids: list[int] = field(default_factory=list)
    validation_sample_seed: int = 42
    history: list[dict] = field(default_factory=list)
    validation_history: list[dict] = field(default_factory=list)
    best_score: float | None = None
    best_epoch: int | None = None
    format_version: int = 2
    continuation_mode: str = "fresh_optimizer"

    def __post_init__(self):
        from .progress import TrainingProgress

        try:
            json.dumps(asdict(self), allow_nan=False)
            config = TrainingConfig.from_config(self.training_config)
            if type(self.format_version) is not int or self.format_version != 2:
                raise ValueError("unsupported training state version")
            if self.continuation_mode != "fresh_optimizer":
                raise ValueError("unsupported continuation mode")
            for name in (
                "next_batch_index",
                "train_batches_seen",
                "optimizer_steps",
                "validation_sample_seed",
            ):
                _integer(getattr(self, name), name)
            _integer(self.next_epoch, "next_epoch", 1)
            ids = self.train_source["sequence_ids"]
            if not isinstance(ids, list) or not ids or len(set(ids)) != len(ids):
                raise ValueError("invalid train source IDs")
            for seq in ids:
                _integer(seq, "source ID", minimum=-(2**63))
            if self.next_batch_index >= len(ids) or self.next_epoch > config.epochs + 1:
                raise ValueError("invalid next batch position")
            if self.next_epoch == config.epochs + 1 and self.next_batch_index != 0:
                raise ValueError("completed training cursor must start the next epoch")
            expected_id = ids[self.next_batch_index]
            if self.next_seq_ix is None:
                if self.next_epoch <= config.epochs:
                    raise ValueError("missing next sequence ID")
            elif type(self.next_seq_ix) is not int or self.next_seq_ix != expected_id:
                raise ValueError("next sequence ID does not match cursor")
            count = (self.next_epoch - 1) * len(ids) + self.next_batch_index
            if self.train_batches_seen != count:
                raise ValueError("training counters do not match cursor")
            if not isinstance(self.validation_seq_ids, list):
                raise ValueError("validation IDs must be a list")
            for seq in self.validation_seq_ids:
                _integer(seq, "validation ID", minimum=-(2**63))
            if len(set(self.validation_seq_ids)) != len(self.validation_seq_ids):
                raise ValueError("duplicate validation IDs")
            if self.validation_sample_seed != config.validation_sample_seed:
                raise ValueError("validation sample seed does not match configuration")
            expected_samples = (
                config.validation_sample_batches if config.validation_every_batches else 0
            )
            if len(self.validation_seq_ids) != expected_samples:
                raise ValueError("validation ID count does not match configuration")
            if expected_samples and self.validation_source is None:
                raise ValueError("missing validation source")
            if len(self.history) != self.next_epoch - 1:
                raise ValueError("epoch history does not match cursor")
            expected_best_epoch = expected_best_score = None
            epoch_optimizer_steps = [0]
            for epoch, record in enumerate(self.history, 1):
                if (
                    type(record["epoch"]) is not int
                    or record["epoch"] != epoch
                    or type(record["training_mse"]) not in (int, float)
                    or not isfinite(record["training_mse"])
                    or record["training_mse"] < 0
                ):
                    raise ValueError("invalid epoch history")
                updates = record.get("optimizer_steps")
                _integer(updates, "epoch optimizer_steps", epoch_optimizer_steps[-1] + 1)
                epoch_optimizer_steps.append(updates)
                if record["validation"] is not None:
                    score = record["validation"]["weighted_pearson"]
                    if (
                        type(score) not in (int, float)
                        or not isfinite(score)
                        or not -1 <= score <= 1
                    ):
                        raise ValueError("invalid validation score in epoch history")
                    if expected_best_score is None or score > expected_best_score:
                        expected_best_epoch, expected_best_score = epoch, score
            if (self.best_epoch is None) != (self.best_score is None):
                raise ValueError("incomplete best validation state")
            if self.best_epoch is not None:
                _integer(self.best_epoch, "best_epoch", 1)
                if (
                    self.best_epoch > len(self.history)
                    or type(self.best_score) not in (int, float)
                    or not -1 <= self.best_score <= 1
                ):
                    raise ValueError("invalid best validation state")
            if (self.best_epoch, self.best_score) != (expected_best_epoch, expected_best_score):
                raise ValueError("best validation state does not match epoch history")
            expected_checks = (
                count // config.validation_every_batches + 1 if expected_samples else 0
            )
            if len(self.validation_history) != expected_checks:
                raise ValueError("validation history does not match training position")
            for index, report in enumerate(self.validation_history):
                if report["train_batches_seen"] != index * config.validation_every_batches:
                    raise ValueError("invalid validation history position")
                if report["validation_seq_ids"] != self.validation_seq_ids:
                    raise ValueError("validation history IDs changed")
            progress = TrainingProgress(config, emit=False)
            progress.restore_state(self.progress_state)
            previous_epoch = self.next_batch_index == 0 and progress.epoch == self.next_epoch - 1
            expected_batches = len(ids) if previous_epoch else self.next_batch_index
            if progress.epoch != self.next_epoch and not previous_epoch:
                raise ValueError("progress epoch does not match cursor")
            if (
                progress.sequences != expected_batches
                or progress.total.metric.blocks_seen != expected_batches
            ):
                raise ValueError("progress statistics do not match cursor")
            window_batches = progress.window.metric.blocks_seen
            interval = config.log_every_sequences
            if (
                (previous_epoch and window_batches != 0)
                or (not previous_epoch and not interval and window_batches != expected_batches)
                or (interval and window_batches >= interval)
                or (
                    interval
                    and (expected_batches - window_batches) // interval
                    != expected_batches // interval
                )
            ):
                raise ValueError("progress window does not match logging position")
            prior_steps = epoch_optimizer_steps[-2] if previous_epoch else epoch_optimizer_steps[-1]
            if self.optimizer_steps != prior_steps + progress.total.updates or (
                previous_epoch and self.optimizer_steps != epoch_optimizer_steps[-1]
            ):
                raise ValueError("optimizer statistics do not match epoch history")
            rows_per_batch = SEQUENCE_LENGTH - WARMUP
            for statistics in (progress.total, progress.window):
                batches = statistics.metric.blocks_seen
                if (
                    statistics.elements != batches * rows_per_batch * len(TARGET_COLUMNS)
                    or statistics.updates < (batches + config.batch_size - 1) // config.batch_size
                    or statistics.metric.selected_rows != batches * rows_per_batch
                    or statistics.metric.nonempty_blocks != batches
                ):
                    raise ValueError("progress statistics do not match completed batches")
            if progress.window.clipped_updates > progress.total.clipped_updates:
                raise ValueError("window clipping statistics exceed epoch totals")
            if progress.window.updates > progress.total.updates or (
                progress.window.metric.blocks_seen == progress.total.metric.blocks_seen
                and progress.window.updates != progress.total.updates
            ):
                raise ValueError("window update statistics exceed epoch totals")
        except (KeyError, TypeError, AttributeError, OverflowError) as error:
            raise ValueError("invalid training state") from error

    def to_dict(self) -> dict:
        """Returns an independent JSON-compatible copy of the saved state."""
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: Mapping) -> "TrainingState":
        """Validates and reconstructs versioned training metadata."""
        if not isinstance(payload, Mapping) or set(payload) != {f.name for f in fields(cls)}:
            raise ValueError("missing or unexpected training state fields")
        return cls(**dict(payload))


def check_resume_compatibility(
    state: TrainingState,
    *,
    training: TrainingConfig,
    train_source: dict,
    validation_source: dict | None,
) -> None:
    """Rejects changed data or settings before any resumed optimizer update."""
    previous = state.training_config
    for name, value in asdict(training).items():
        if name not in {"device", "epochs"} and value != previous[name]:
            raise ValueError(f"cannot change training parameter on continuation: {name}")
    if training.epochs < previous["epochs"] or state.next_epoch > training.epochs:
        raise ValueError("no remaining epochs; increase total training.epochs")
    if train_source != state.train_source or validation_source != state.validation_source:
        raise ValueError("training/validation source, mask, order or limit changed")


@torch.no_grad()
def _clip_grad_norm_float64_(parameters: Iterable[nn.Parameter], max_norm: float) -> torch.Tensor:
    """Clip dense gradients without overflowing a float32 L2 norm."""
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


@dataclass(frozen=True)
class BatchTrainingResult:
    """Contains observations from one model-defined complete-batch update."""

    predictions: tuple[np.ndarray, ...] | None
    statistics: "TrainingStatistics"


def iter_training_groups(
    data: Iterable[SequenceBatch],
    batch_size: int,
    *,
    validation_every_batches: int = 0,
    train_batches_seen: int = 0,
) -> Iterator[tuple[SequenceBatch, ...]]:
    """Groups adjacent batches, stopping exactly at validation boundaries."""
    _integer(batch_size, "batch_size", 1)
    _integer(validation_every_batches, "validation_every_batches")
    _integer(train_batches_seen, "train_batches_seen")
    iterator = iter(data)
    while True:
        size = batch_size
        if validation_every_batches:
            size = min(
                size, validation_every_batches - train_batches_seen % validation_every_batches
            )
        group = tuple(islice(iterator, size))
        if not group:
            return
        train_batches_seen += len(group)
        yield group


def fit_recurrent_batch(
    network: nn.Module,
    batches: tuple[SequenceBatch, ...],
    *,
    optimizer: torch.optim.Optimizer,
    training: TrainingConfig,
    collect_predictions: bool = True,
    epoch: int = 0,
) -> BatchTrainingResult:
    """Trains causal chunks using the network's state lifecycle methods."""
    from .progress import TrainingStatistics

    if not batches:
        raise ValueError("training requires a nonempty group")
    for batch in batches:
        batch.validate()
        if batch.targets is None:
            raise ValueError("training requires targets")
    device = next(network.parameters()).device
    predictions = (
        tuple(np.empty(batch.targets.shape, np.float32) for batch in batches)
        if collect_predictions
        else None
    )
    statistics = TrainingStatistics()
    hidden = network.initial_state(len(batches))
    for start in range(0, len(batches[0].steps), training.chunk_length):
        stop = min(start + training.chunk_length, len(batches[0].steps))
        x = torch.from_numpy(np.stack([batch.features[start:stop] for batch in batches])).to(device)
        output, hidden = network(x, hidden)
        if predictions is not None:
            values = output.detach().cpu().numpy()
            for prediction, value in zip(predictions, values, strict=True):
                prediction[start:stop] = value
        selected = torch.from_numpy(
            np.stack([batch.need_prediction[start:stop] for batch in batches])
        ).to(device)
        if selected.any():
            target = torch.from_numpy(
                np.stack([batch.targets[start:stop] for batch in batches])
            ).to(device)
            loss = (output[selected] - target[selected]).square().mean()
            if not torch.isfinite(loss):
                raise ValueError("nonfinite training loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            gradient_norm = _clip_grad_norm_float64_(network.parameters(), training.gradient_clip)
            if _logger.isEnabledFor(logging.DEBUG):
                _logger.debug(
                    "Recurrent chunk: epoch=%d seq_ix=%s start=%d stop=%d loss=%.6g grad_norm=%.6g",
                    epoch,
                    batches[0].seq_ix if len(batches) == 1 else [batch.seq_ix for batch in batches],
                    start,
                    stop,
                    float(loss.detach()),
                    float(gradient_norm),
                )
            optimizer.step()
            statistics.add_step(
                float(loss.detach()),
                int(selected.sum()) * 2,
                float(gradient_norm),
                training.gradient_clip,
            )
        hidden = network.detach_state(hidden)
    return BatchTrainingResult(predictions, statistics)


def fit(
    model: "PyTorchModel",
    train_data: Iterable[SequenceBatch],
    *,
    val_data: Iterable[SequenceBatch] | None = None,
    training: TrainingConfig,
    checkpoint_dir: Path | None = None,
) -> "PyTorchModel":
    """Fits causal batches and saves completed-batch checkpoints after validation.

    Args:
        model: PyTorch model providing the batch-specific training recipe.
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
    from hft.evaluation.evaluator import evaluate_validation

    from .progress import TrainingProgress

    if iter(train_data) is train_data or (val_data is not None and iter(val_data) is val_data):
        raise ValueError("training and validation sources must be re-iterable")
    for source in (train_data, val_data):
        if source is None:
            continue
        if isinstance(source, SequenceDataset):
            width, columns = len(source.feature_columns), source.feature_columns
        else:
            first = next(iter(source), None)
            if first is None:
                continue
            first.validate()
            width, columns = first.features.shape[1], first.feature_columns
        model.validate_input_schema(width, columns)
        if source is train_data and model.feature_columns is None and columns is not None:
            model.feature_columns = tuple(columns)
    resume = model._resume_state
    monitoring = training.validation_every_batches > 0
    if monitoring and (not isinstance(val_data, SequenceDataset) or checkpoint_dir is None):
        raise ValueError("mini-validation requires val_data SequenceDataset and checkpoint_dir")
    checkpointing = checkpoint_dir is not None and val_data is not None
    if resume is not None and not checkpointing:
        raise ValueError("loaded checkpoint requires validation and a new checkpoint_dir")
    root = Path(checkpoint_dir).resolve() if checkpoint_dir is not None else None
    if resume is not None and model._checkpoint_origin is not None:
        origin = model._checkpoint_origin
        if root == origin.parent or root == origin or origin in root.parents:
            raise ValueError("continuation must use a new checkpoint directory")
    if root is not None and root.exists() and (not root.is_dir() or any(root.iterdir())):
        raise FileExistsError(f"checkpoint directory already contains a run: {root}")
    train_source = validation_source = None
    if checkpointing:
        if not isinstance(train_data, SequenceDataset):
            raise ValueError("checkpoint training requires SequenceDataset")
        train_source = describe_source(train_data)
        validation_source = describe_source(val_data)
        if not train_source["sequence_ids"]:
            raise ValueError("empty training dataset")
    if resume is not None:
        if model.architecture != model._resume_architecture:
            raise ValueError("checkpoint model architecture changed")
        check_resume_compatibility(
            resume,
            training=training,
            train_source=train_source,
            validation_source=validation_source,
        )
    monitor = None
    if monitoring:
        source = SequenceDataset(
            val_data.path, mask_path=val_data.mask_path, feature_columns=val_data.feature_columns
        )
        monitor = (
            source.select(resume.validation_seq_ids)
            if resume is not None
            else source.sample(training.validation_sample_batches, training.validation_sample_seed)
        )
    model.fitted = False
    progress = (
        TrainingProgress(training, emit=bool(training.log_every_sequences))
        if training.log_every_sequences or checkpointing
        else None
    )
    try:
        device = torch.device(training.device)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise ValueError("requested CUDA device is unavailable")
        model.network.to(device)
        if resume is None:
            model.reset_parameters(training.seed)
    except (RuntimeError, AssertionError) as error:
        raise ValueError(f"unavailable training device: {training.device}") from error
    optimizer = torch.optim.AdamW(
        model.network.parameters(), lr=training.learning_rate, weight_decay=training.weight_decay
    )
    if resume is None:
        model.history, model.selected_epoch, model.validation_history = [], None, []
    else:
        model.history = [EpochRecord(**record) for record in deepcopy(resume.history)]
        model.selected_epoch = resume.best_epoch
        model.validation_history = deepcopy(resume.validation_history)
        progress.restore_state(resume.progress_state)
    model.resolved_config = {
        **model.resolved_config,
        "model": {
            "_target_": f"{type(model).__module__}.{type(model).__qualname__}",
            **model.architecture,
        },
        "training": asdict(training),
    }
    best_score = (
        resume.best_score if resume is not None and resume.best_score is not None else -float("inf")
    )
    best_weights = model._resume_best_weights if resume is not None else None
    train_batches_seen = resume.train_batches_seen if resume is not None else 0
    optimizer_steps = resume.optimizer_steps if resume is not None else 0
    first_epoch = resume.next_epoch if resume is not None else 1
    first_batch = resume.next_batch_index if resume is not None else 0
    model._resume_state = model._resume_best_weights = None

    def checkpoint(epoch, batch_index, *, mini_report=None, full_report=None):
        state = TrainingState(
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
            history=[asdict(v) for v in model.history],
            validation_history=deepcopy(model.validation_history),
            best_score=best_score if model.selected_epoch is not None else None,
            best_epoch=model.selected_epoch,
        )
        model._save_checkpoint(
            root / f"batch-{train_batches_seen:010d}",
            state,
            validation_report=mini_report,
            full_validation_report=full_report,
            best_weights=best_weights if model.selected_epoch is not None else None,
        )

    try:
        for epoch in range(first_epoch, training.epochs + 1):
            model.network.train()
            start_batch = first_batch if epoch == first_epoch else 0
            if progress is not None and not (
                resume is not None and epoch == first_epoch and start_batch > 0
            ):
                progress.start_epoch(epoch)
            if resume is None and epoch == 1 and monitor is not None:
                report = evaluate_validation(
                    model,
                    monitor,
                    epoch=epoch,
                    train_batches_seen=0,
                    artifact=root / "batch-0000000000",
                    scope="mini",
                )
                model.validation_history.append(report)
                progress.validation(report)
                checkpoint(epoch, 0, mini_report=report)
            total, elements = (
                (progress.total.loss_total, progress.total.elements) if start_batch else (0.0, 0)
            )
            seen = set()
            pending_mini = None
            epoch_data = train_data.iter_from(start_batch) if start_batch else train_data
            batch_index = start_batch
            groups = iter_training_groups(
                epoch_data,
                training.batch_size,
                validation_every_batches=training.validation_every_batches,
                train_batches_seen=train_batches_seen,
            )
            for batches in groups:
                for batch in batches:
                    model.validate_batch(batch)
                    if model.feature_columns is None and batch.feature_columns is not None:
                        model.feature_columns = tuple(batch.feature_columns)
                    if batch.seq_ix in seen:
                        raise ValueError("duplicate training sequence ID")
                    seen.add(batch.seq_ix)
                    if batch.targets is None:
                        raise ValueError("training requires targets")
                result = model.fit_batch(
                    batches,
                    optimizer=optimizer,
                    training=training,
                    collect_predictions=progress is not None,
                    epoch=epoch,
                )
                total += result.statistics.loss_total
                elements += result.statistics.elements
                optimizer_steps += result.statistics.updates
                if progress is not None:
                    progress.add_batch(batches, result)
                train_batches_seen += len(batches)
                batch_index += len(batches)
                pending_mini = None
                if (
                    monitor is not None
                    and train_batches_seen % training.validation_every_batches == 0
                ):
                    pending_mini = evaluate_validation(
                        model,
                        monitor,
                        epoch=epoch,
                        train_batches_seen=train_batches_seen,
                        artifact=root / f"batch-{train_batches_seen:010d}",
                        scope="mini",
                    )
                    model.validation_history.append(pending_mini)
                    progress.validation(pending_mini)
                last_batch = checkpointing and batch_index == len(train_source["sequence_ids"])
                if pending_mini is not None and not last_batch:
                    checkpoint(epoch, batch_index, mini_report=pending_mini)
            if not elements:
                raise ValueError("empty training dataset or no training targets")
            if progress is not None:
                progress.finish_interval()
            model.fitted = True
            report = None
            if val_data is not None:
                limited = getattr(val_data, "max_sequences", None) is not None
                report = evaluate_validation(
                    model,
                    val_data,
                    epoch=epoch,
                    train_batches_seen=train_batches_seen,
                    artifact=root / f"batch-{train_batches_seen:010d}" if checkpointing else None,
                    scope="limited" if limited else "full",
                )
                # Otherwise the enabled epoch summary already includes validation.
                if checkpointing or progress is None:
                    TrainingProgress.validation(report)
            model.history.append(EpochRecord(epoch, total / elements, report, optimizer_steps))
            if report is None or report["weighted_pearson"] > best_score:
                best_score = report["weighted_pearson"] if report else best_score
                best_weights = {
                    k: v.detach().cpu().clone() for k, v in model.network.state_dict().items()
                }
                model.selected_epoch = epoch
            if progress is not None:
                progress.finish_epoch(report, model.selected_epoch)
            if checkpointing:
                checkpoint(epoch + 1, 0, mini_report=pending_mini, full_report=report)
        model.network.cpu().load_state_dict(best_weights)
        model.network.eval()
    except Exception:
        model.fitted = False
        raise
    return model
