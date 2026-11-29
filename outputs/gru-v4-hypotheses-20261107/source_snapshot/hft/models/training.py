import hashlib
import json
import logging
import random
import warnings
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
    chunk_length: int = 100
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
    loss: dict = field(default_factory=lambda: {"name": "weighted_mse"})

    def __post_init__(self):
        if not isinstance(self.loss, Mapping) or set(self.loss) != {"name"} or self.loss["name"] not in {"mse", "weighted_mse"}:
            raise ValueError("invalid experimental loss configuration")
        object.__setattr__(self, "loss", dict(self.loss))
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
    """Records a completed-batch cursor and the supported continuation mode."""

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
            if type(self.format_version) is not int or self.format_version not in {2, 3}:
                raise ValueError("unsupported training state version")
            if (self.format_version, self.continuation_mode) not in {
                (2, "fresh_optimizer"),
                (3, "restore_optimizer"),
            }:
                raise ValueError("unsupported continuation mode")
            if self.continuation_mode == "restore_optimizer" and (
                self.next_epoch < 2 or self.next_batch_index != 0
            ):
                raise ValueError("optimizer restoration requires a completed epoch")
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


def _snapshot_payload(value):
    """Copies tensor/container state into a weights_only-compatible CPU snapshot."""
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: _snapshot_payload(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_snapshot_payload(item) for item in value)
    if value is None or type(value) in {str, int, float, bool}:
        return value
    raise ValueError("unsupported optimizer/RNG payload value")


def _capture_resume_payload(
    network: nn.Module, optimizer: torch.optim.Optimizer, device: torch.device
) -> dict:
    """Captures AdamW and RNG after epoch validation, independently of live tensors."""
    if type(optimizer) is not torch.optim.AdamW:
        raise ValueError("epoch continuation requires AdamW")
    numpy_state = np.random.get_state()
    cuda = device.type == "cuda"
    return _snapshot_payload(
        dict(
            optimizer=optimizer.state_dict(),
            parameter_names=[name for name, _ in network.named_parameters()],
            device=dict(
                type=device.type,
                index=(device.index if device.index is not None else torch.cuda.current_device())
                if cuda
                else None,
                cuda_count=torch.cuda.device_count() if cuda else 0,
            ),
            rng=dict(
                python=random.getstate(),
                numpy=dict(
                    algorithm=numpy_state[0],
                    keys=numpy_state[1].tolist(),
                    position=numpy_state[2],
                    has_gauss=numpy_state[3],
                    cached_gaussian=numpy_state[4],
                ),
                torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if cuda else [],
            ),
        )
    )


def _numpy_rng_state(value: dict) -> tuple:
    """Decodes the primitive NumPy MT19937 state without loading pickled objects."""
    if set(value) != {"algorithm", "keys", "position", "has_gauss", "cached_gaussian"}:
        raise ValueError("invalid NumPy RNG fields")
    keys = value["keys"]
    if (
        value["algorithm"] != "MT19937"
        or not isinstance(keys, list)
        or len(keys) != 624
        or any(type(k) is not int or not 0 <= k < 2**32 for k in keys)
        or type(value["position"]) is not int
        or not 0 <= value["position"] <= 624
        or type(value["has_gauss"]) is not int
        or value["has_gauss"] not in {0, 1}
        or type(value["cached_gaussian"]) not in {int, float}
        or not isfinite(value["cached_gaussian"])
    ):
        raise ValueError("invalid NumPy RNG state")
    return (
        "MT19937",
        np.array(keys, dtype=np.uint32),
        value["position"],
        value["has_gauss"],
        value["cached_gaussian"],
    )


def _validate_resume_payload(payload: Mapping, network: nn.Module) -> dict:
    """Validates an epoch payload without changing weights or global generators.

    Returns an independent CPU snapshot. Invalid state raises ValueError before
    persistence or optimizer updates. Only the shared loop's single-group AdamW
    contract is accepted; parameters with no gradients may have no accumulators.
    """
    try:
        if not isinstance(payload, Mapping) or set(payload) != {
            "optimizer",
            "rng",
            "parameter_names",
            "device",
        }:
            raise ValueError("missing or unexpected optimizer/RNG payload fields")
        payload = _snapshot_payload(dict(payload))
        parameters = list(network.parameters())
        if payload["parameter_names"] != [name for name, _ in network.named_parameters()]:
            raise ValueError("optimizer parameter names/order changed")
        saved = payload["optimizer"]
        if set(saved) != {"state", "param_groups"} or len(saved["param_groups"]) != 1:
            raise ValueError("invalid AdamW parameter groups")
        if not isinstance(saved["state"], dict) or not saved["state"]:
            raise ValueError("epoch checkpoint has no AdamW accumulators")
        group = saved["param_groups"][0]
        for key in ("lr", "weight_decay"):
            if (
                type(group[key]) not in {int, float}
                or not isfinite(group[key])
                or group[key] < 0
                or (key == "lr" and group[key] == 0)
            ):
                raise ValueError("invalid AdamW hyperparameter")
        expected = torch.optim.AdamW(
            parameters, lr=group["lr"], weight_decay=group["weight_decay"]
        ).state_dict()["param_groups"][0]
        if group != expected or any(
            type(k) is not int or not 0 <= k < len(parameters) for k in saved["state"]
        ):
            raise ValueError("incompatible AdamW parameter groups")
        for index, moment in saved["state"].items():
            if set(moment) != {"step", "exp_avg", "exp_avg_sq"}:
                raise ValueError("invalid AdamW accumulator fields")
            step = moment["step"]
            if (
                not isinstance(step, torch.Tensor)
                or step.ndim != 0
                or not torch.isfinite(step)
                or step.item() < 0
                or step.item() != int(step.item())
            ):
                raise ValueError("invalid AdamW step")
            for name in ("exp_avg", "exp_avg_sq"):
                value = moment[name]
                if (
                    not isinstance(value, torch.Tensor)
                    or value.shape != parameters[index].shape
                    or value.dtype != parameters[index].dtype
                    or not torch.isfinite(value).all()
                ):
                    raise ValueError("invalid AdamW accumulator")
            if (moment["exp_avg_sq"] < 0).any():
                raise ValueError("negative AdamW second moment")
        origin, rng = payload["device"], payload["rng"]
        if set(origin) != {"type", "index", "cuda_count"} or origin["type"] not in {"cpu", "cuda"}:
            raise ValueError("invalid checkpoint device")
        if type(origin["cuda_count"]) is not int or origin["cuda_count"] < 0:
            raise ValueError("invalid CUDA generator count")
        if origin["type"] == "cpu":
            if origin["index"] is not None or origin["cuda_count"] != 0:
                raise ValueError("invalid CPU checkpoint device")
        elif type(origin["index"]) is not int or not 0 <= origin["index"] < origin["cuda_count"]:
            raise ValueError("invalid CUDA checkpoint device")
        if set(rng) != {"python", "numpy", "torch", "cuda"}:
            raise ValueError("invalid RNG fields")
        random.Random().setstate(rng["python"])
        np.random.RandomState().set_state(_numpy_rng_state(rng["numpy"]))
        torch.Generator().set_state(rng["torch"])
        if not isinstance(rng["cuda"], list) or len(rng["cuda"]) != origin["cuda_count"]:
            raise ValueError("missing CUDA RNG state")
        for value in rng["cuda"]:
            if (
                not isinstance(value, torch.Tensor)
                or value.dtype != torch.uint8
                or value.ndim != 1
                # CUDA stores an int64 seed and optional int64 Philox offset.
                or value.numel() not in {8, 16}
            ):
                raise ValueError("invalid CUDA RNG state")
            if torch.cuda.is_initialized():
                # Parse with a local generator without changing the global RNG.
                # CPU-only loading must not initialize CUDA for validation.
                torch.Generator(device="cuda").set_state(value)
    except (KeyError, TypeError, AttributeError, RuntimeError, OverflowError) as error:
        raise ValueError("invalid optimizer/RNG payload") from error
    return payload


def _restore_resume_payload(
    payload: Mapping, network: nn.Module, optimizer: torch.optim.Optimizer, device: torch.device
) -> None:
    """Restores AdamW and applicable RNG immediately before resumed training."""
    payload = _validate_resume_payload(payload, network)
    configured = optimizer.param_groups[0]
    saved_group = payload["optimizer"]["param_groups"][0]
    if any(saved_group[key] != configured[key] for key in ("lr", "weight_decay")):
        raise ValueError("optimizer hyperparameters differ from training configuration")
    optimizer.load_state_dict(payload["optimizer"])
    rng, origin = payload["rng"], payload["device"]
    if device.type == "cuda":
        index = device.index if device.index is not None else torch.cuda.current_device()
        if origin == dict(type="cuda", index=index, cuda_count=torch.cuda.device_count()):
            torch.cuda.set_rng_state_all(rng["cuda"])
        else:
            warnings.warn(
                "Training device changed; CUDA RNG cannot be fully restored",
                RuntimeWarning,
                stacklevel=2,
            )
    elif origin["type"] == "cuda":
        warnings.warn(
            "Training device changed; CUDA RNG is not restored on CPU", RuntimeWarning, stacklevel=2
        )
    random.setstate(rng["python"])
    np.random.set_state(_numpy_rng_state(rng["numpy"]))
    torch.set_rng_state(rng["torch"])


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
    """Trains causal chunks, flushing CUDA reporting at the group boundary.

    Returned predictions and statistics are CPU values. CUDA buffers contain
    detached observations only; loss, clipping and optimizer updates still run
    on every selected chunk, including their existing finite-value checks.
    """
    from .progress import TrainingStatistics

    if not batches:
        raise ValueError("training requires a nonempty group")
    for batch in batches:
        batch.validate()
        if batch.targets is None:
            raise ValueError("training requires targets")
    device = next(network.parameters()).device
    defer_reporting = device.type == "cuda"
    predictions = (
        tuple(np.empty(batch.targets.shape, np.float32) for batch in batches)
        if collect_predictions and not defer_reporting
        else None
    )
    cuda_predictions = (
        torch.empty(
            (len(batches), len(batches[0].steps), batches[0].targets.shape[-1]),
            device=device,
            dtype=torch.float32,
        )
        if collect_predictions and defer_reporting
        else None
    )
    deferred_statistics = []
    statistics = TrainingStatistics()
    hidden = network.initial_state(len(batches))
    for start in range(0, len(batches[0].steps), training.chunk_length):
        stop = min(start + training.chunk_length, len(batches[0].steps))
        x = torch.from_numpy(np.stack([batch.features[start:stop] for batch in batches])).to(device)
        output, hidden = network(x, hidden)
        if cuda_predictions is not None:
            cuda_predictions[:, start:stop].copy_(output.detach())
        elif predictions is not None:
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
            errors = (output[selected] - target[selected]).square()
            mse = errors.mean()
            if training.loss["name"] == "weighted_mse":
                weights = target[selected].clamp(-2, 2).abs()
                loss = ((weights * errors).sum(0) / weights.sum(0).clamp_min(1e-8)).mean()
            else:
                loss = mse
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
            if defer_reporting:
                deferred_statistics.append((mse.detach(), selected.sum(), gradient_norm.detach()))
            else:
                statistics.add_step(
                    float(mse.detach()),
                    int(selected.sum()) * 2,
                    float(gradient_norm),
                    training.gradient_clip,
                )
        hidden = network.detach_state(hidden)
    if deferred_statistics:
        losses = torch.stack([value[0] for value in deferred_statistics]).cpu().tolist()
        counts = torch.stack([value[1] for value in deferred_statistics]).cpu().tolist()
        norms = torch.stack([value[2] for value in deferred_statistics]).cpu().tolist()
        # Preserve the original order and precision of Python accumulation.
        for loss_value, count, norm in zip(losses, counts, norms, strict=True):
            statistics.add_step(loss_value, count * 2, norm, training.gradient_clip)
    if cuda_predictions is not None:
        predictions = tuple(value.copy() for value in cuda_predictions.cpu().numpy())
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
    if resume is not None:
        if resume.continuation_mode == "restore_optimizer":
            _restore_resume_payload(model._resume_payload, model.network, optimizer, device)
        else:
            warnings.warn(
                "Checkpoint has no optimizer/RNG state; continuing with fresh AdamW",
                RuntimeWarning,
                stacklevel=2,
            )
    model._resume_state = model._resume_best_weights = model._resume_payload = None

    def checkpoint(
        epoch, batch_index, *, mini_report=None, full_report=None, restore_optimizer=False
    ):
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
            format_version=3 if restore_optimizer else 2,
            continuation_mode="restore_optimizer" if restore_optimizer else "fresh_optimizer",
        )
        model._save_checkpoint(
            root / f"batch-{train_batches_seen:010d}",
            state,
            validation_report=mini_report,
            full_validation_report=full_report,
            best_weights=best_weights if model.selected_epoch is not None else None,
            resume_payload=_capture_resume_payload(model.network, optimizer, device)
            if restore_optimizer
            else None,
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
                checkpoint(
                    epoch + 1,
                    0,
                    mini_report=pending_mini,
                    full_report=report,
                    restore_optimizer=True,
                )
            if _experiment_epoch_end(model, epoch, report):
                break
        model.network.cpu().load_state_dict(best_weights)
        model.network.eval()
    except Exception:
        model.fitted = False
        raise
    return model

class AffineCalibrationStats:
    """Mergeable float64 sufficient statistics for weighted affine least squares.

    Labels are clipped to the official metric range; predictions remain raw.
    Each target is weighted by the absolute clipped label independently.
    """

    def __init__(self):
        self.moments = np.zeros((6, 2), np.float64)
        self.selected_rows = 0

    def add(self, targets, predictions, mask):
        y, p, mask = np.asarray(targets), np.asarray(predictions), np.asarray(mask)
        if (
            y.ndim != 2
            or y.shape[1] != 2
            or p.shape != y.shape
            or mask.shape != (len(y),)
            or mask.dtype != np.bool_
        ):
            raise ValueError("expected two-target arrays and a boolean row mask")
        y = np.clip(y[mask].astype(np.float64), -2, 2)
        p = p[mask].astype(np.float64)
        if not np.isfinite(y).all() or not np.isfinite(p).all():
            raise ValueError("nonfinite calibration values")
        w = np.abs(y)
        other = type(self)()
        weight = w.sum(0)
        mean_p = np.divide((w * p).sum(0), weight, out=np.zeros(2), where=weight > 0)
        mean_y = np.divide((w * y).sum(0), weight, out=np.zeros(2), where=weight > 0)
        pc, yc = p - mean_p, y - mean_y
        other.moments = np.stack(
            [
                weight,
                mean_p,
                mean_y,
                (w * pc * pc).sum(0),
                (w * pc * yc).sum(0),
                (w * yc * yc).sum(0),
            ]
        )
        other.selected_rows = len(y)
        self.merge(other)

    def merge(self, other):
        weight, mp, my, m2p, cross, m2y = self.moments
        ow, op, oy, om2p, ocross, om2y = other.moments
        total = weight + ow
        ratio = np.divide(ow, total, out=np.zeros(2), where=total > 0)
        correction = weight * ratio
        dp, dy = op - mp, oy - my
        self.moments = np.stack(
            [
                total,
                mp + dp * ratio,
                my + dy * ratio,
                m2p + om2p + dp * dp * correction,
                cross + ocross + dp * dy * correction,
                m2y + om2y + dy * dy * correction,
            ]
        )
        self.selected_rows += other.selected_rows

    def to_dict(self):
        return dict(
            encoding="centered-weighted-v1",
            moments=self.moments.tolist(),
            selected_rows=self.selected_rows,
        )

    @classmethod
    def from_dict(cls, value):
        result = cls()
        result.moments = np.asarray(value["moments"], np.float64)
        result.selected_rows = value["selected_rows"]
        if (
            value.get("encoding") != "centered-weighted-v1"
            or result.moments.shape != (6, 2)
            or not np.isfinite(result.moments).all()
            or (result.moments[0] < 0).any()
            or type(result.selected_rows) is not int
            or result.selected_rows < 0
        ):
            raise ValueError("invalid affine statistics")
        return result

    def fit(self):
        weight, mp, my, m2p, cross, _ = self.moments
        if (weight <= 0).any():
            raise ValueError("calibration requires positive weight for each target")
        variance = m2p / weight
        if (variance <= 1e-12).any():
            raise ValueError("calibration prediction variance must exceed 1e-12")
        a = cross / m2p
        b = my - a * mp
        with np.errstate(over="ignore"):
            a, b = a.astype(np.float32), b.astype(np.float32)
        if not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError("nonfinite calibration coefficients")
        return dict(a=a.tolist(), b=b.tolist())
