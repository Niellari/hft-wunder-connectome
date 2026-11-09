import hashlib
import json
import logging
import math
import random
import warnings
from collections.abc import Iterable, Iterator, Mapping
from copy import deepcopy
from dataclasses import asdict, dataclass, field, fields
from itertools import islice
from math import isfinite
from pathlib import Path
from time import perf_counter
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
    mode: str = "auto"
    optimizer_policy: str = "auto"
    train_history_every_batches: int = 5
    checkpoint_every_batches: int = 1000
    strategy: str = "single"
    distributed_timeout_seconds: int = 3600
    scheduler: dict = field(default_factory=dict)
    loss: dict = field(default_factory=lambda: {"name": "mse"})
    stability: dict = field(default_factory=dict)
    loader: dict = field(default_factory=dict)
    tuning: dict = field(default_factory=dict)
    profiling: dict = field(default_factory=dict)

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
            "train_history_every_batches",
            "checkpoint_every_batches",
            "distributed_timeout_seconds",
        ):
            value = getattr(self, name)
            if type(value) is not int or value < (
                1
                if name
                in {
                    "epochs",
                    "chunk_length",
                    "batch_size",
                    "validation_sample_batches",
                    "train_history_every_batches",
                    "distributed_timeout_seconds",
                }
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
        if self.mode not in {"auto", "fresh", "resume", "finetune"}:
            raise ValueError("unknown training mode")
        if self.optimizer_policy not in {"auto", "reset", "restore"}:
            raise ValueError("unknown optimizer_policy")
        if self.strategy not in {"single", "ddp"}:
            raise ValueError("unknown strategy")
        if not isinstance(self.loss, Mapping) or set(self.loss) != {"name"}:
            raise ValueError("invalid loss options")
        if self.loss["name"] not in {"mse", "weighted_mse", "tail_weighted_mse"}:
            raise ValueError("unknown loss name")
        object.__setattr__(self, "loss", dict(self.loss))
        defaults = {
            "scheduler": {"kind": "constant", "decay_updates": None, "min_learning_rate": 0.0},
            "stability": {"mode": "skip", "retry_min_chunk_length": 16, "retry_max_attempts": 3},
            "loader": {
                "num_workers": 0,
                "prefetch_factor": 2,
                "pin_memory": True,
                "prefetch_groups": 2,
            },
            "tuning": {
                "enabled": False,
                "batch_sizes": [1, 2, 4, 8, 16, 32, 64],
                "warmup_groups": 1,
                "active_groups": 3,
                "repeats": 3,
                "memory_fraction": 0.85,
            },
            "profiling": {
                "enabled": False,
                "warmup_groups": 1,
                "active_groups": 3,
                "repeats": 3,
                "trace_dir": None,
            },
        }
        for name, base in defaults.items():
            value = getattr(self, name)
            if not isinstance(value, Mapping) or set(value) - set(base):
                raise ValueError(f"invalid {name} options")
            object.__setattr__(self, name, {**base, **deepcopy(dict(value))})
        if self.scheduler["kind"] not in {"constant", "linear", "cosine"}:
            raise ValueError("invalid scheduler kind")
        if self.scheduler["kind"] != "constant":
            _integer(self.scheduler["decay_updates"], "decay_updates", 1)
        minimum = self.scheduler["min_learning_rate"]
        if (
            isinstance(minimum, bool)
            or not isinstance(minimum, (int, float))
            or not 0 <= minimum <= self.learning_rate
        ):
            raise ValueError("invalid min_learning_rate")
        if self.stability["mode"] not in {"skip", "raise", "retry_shorter"}:
            raise ValueError("invalid stability mode")
        _integer(self.stability["retry_min_chunk_length"], "retry_min_chunk_length", 1)
        _integer(self.stability["retry_max_attempts"], "retry_max_attempts")
        _integer(self.loader["num_workers"], "num_workers")
        _integer(self.loader["prefetch_factor"], "prefetch_factor", 1)
        _integer(self.loader["prefetch_groups"], "prefetch_groups")
        for name in ("tuning", "profiling"):
            options = getattr(self, name)
            if type(options["enabled"]) is not bool:
                raise ValueError(f"invalid {name}.enabled")
            for key in ("warmup_groups", "active_groups", "repeats"):
                _integer(options[key], f"{name}.{key}", 0 if key == "warmup_groups" else 1)
        if type(self.loader["pin_memory"]) is not bool:
            raise ValueError("invalid loader.pin_memory")
        for key in ("batch_sizes",):
            candidates = self.tuning[key]
            if (key == "batch_sizes" and not candidates) or not isinstance(
                candidates, (list, tuple)
            ):
                raise ValueError(f"invalid tuning.{key}")
            for value in candidates:
                _integer(value, f"tuning.{key}", 1)
        if not 0 < self.tuning["memory_fraction"] <= 1:
            raise ValueError("invalid tuning.memory_fraction")

    @classmethod
    def from_config(cls, config: Mapping) -> "TrainingConfig":
        from omegaconf import OmegaConf

        # Nested Hydra lists/dictionaries must be plain values in artifact metadata.
        values = OmegaConf.to_container(
            config if OmegaConf.is_config(config) else OmegaConf.create(config), resolve=True
        )
        # Earlier checkpoint versions stored controls superseded by shared training settings.
        for name in (
            "checkpoint_every_seconds",
            "validation_device",
            "validation_batch_size",
            "validation_chunk_length",
        ):
            values.pop(name, None)
        if isinstance(values.get("tuning"), dict):
            values["tuning"].pop("chunk_lengths", None)
            values["tuning"].pop("apply_chunk_length", None)
        return cls(**values)


@dataclass(frozen=True)
class EpochRecord:
    epoch: int
    training_mse: float | None
    validation: dict | None = None
    optimizer_steps: int | None = None
    stage_id: str = "legacy"
    unstable: bool = False
    training_loss: float | None = None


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
    stage_id: str = "legacy"
    train_history: list[dict] = field(default_factory=list)
    provenance: dict = field(default_factory=dict)
    baseline_validation: dict | None = None
    world_size: int = 1
    scheduler_updates: int = 0

    def __post_init__(self):
        from .progress import TrainingProgress

        if self.format_version == 3:
            self._validate_current()
            return
        try:
            json.dumps(asdict(self), allow_nan=False)
            config = TrainingConfig.from_config({"loss": {"name": "mse"}, **self.training_config})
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
        added = {
            "stage_id",
            "train_history",
            "provenance",
            "baseline_validation",
            "world_size",
            "scheduler_updates",
        }
        names = {f.name for f in fields(cls)}
        missing = names - set(payload) if isinstance(payload, Mapping) else names
        if (
            not isinstance(payload, Mapping)
            or set(payload) - names
            or missing - (added if payload.get("format_version") in {2, 3} else set())
            or (payload.get("format_version") == 3 and missing and missing != added)
        ):
            raise ValueError("missing or unexpected training state fields")
        return cls(**dict(payload))

    def _validate_current(self) -> None:
        """Checks stage-local cursor and partial statistics, including skipped updates."""
        from .progress import TrainingProgress

        try:
            json.dumps(asdict(self), allow_nan=False)
            config = TrainingConfig.from_config({"loss": {"name": "mse"}, **self.training_config})
            if type(self.format_version) is not int or self.continuation_mode not in {
                "restore_optimizer",
                "fresh_optimizer",
                "legacy_fresh_optimizer",
            }:
                raise ValueError("unsupported training state version or continuation mode")
            for name in (
                "next_batch_index",
                "train_batches_seen",
                "optimizer_steps",
                "scheduler_updates",
                "validation_sample_seed",
            ):
                _integer(getattr(self, name), name)
            _integer(self.next_epoch, "next_epoch", 1)
            _integer(self.world_size, "world_size", 1)
            ids = self.train_source["sequence_ids"]
            if not isinstance(ids, list) or not ids or len(set(ids)) != len(ids):
                raise ValueError("invalid train source IDs")
            for seq in ids:
                _integer(seq, "source ID", -(2**63))
            if (
                not 0 <= self.next_batch_index < len(ids)
                or not self.next_epoch <= config.epochs + 1
            ):
                raise ValueError("invalid next batch position")
            if self.next_epoch == config.epochs + 1 and self.next_batch_index:
                raise ValueError("completed cursor must start next epoch")
            expected_id = ids[self.next_batch_index] if self.next_epoch <= config.epochs else None
            if self.next_seq_ix != expected_id:
                raise ValueError("next sequence ID does not match cursor")
            if self.train_batches_seen != (self.next_epoch - 1) * len(ids) + self.next_batch_index:
                raise ValueError("training counters do not match cursor")
            if (
                not isinstance(self.stage_id, str)
                or not self.stage_id
                or not isinstance(self.provenance, dict)
            ):
                raise ValueError("invalid stage provenance")
            active = [r for r in self.history if r.get("stage_id", "legacy") == self.stage_id]
            if len(active) != self.next_epoch - 1:
                raise ValueError("epoch history does not match cursor")
            previous = 0
            candidates = []
            if self.baseline_validation is not None:
                candidates.append((0, self.baseline_validation["weighted_pearson"]))
            for epoch, record in enumerate(active, 1):
                mse = record["training_mse"]
                if record["epoch"] != epoch or (mse is not None and (not isfinite(mse) or mse < 0)):
                    raise ValueError("invalid epoch history")
                previous = _integer(record["optimizer_steps"], "epoch optimizer_steps", previous)
                if record.get("validation") is not None:
                    candidates.append((epoch, record["validation"]["weighted_pearson"]))
            for _, score in candidates:
                if (
                    isinstance(score, bool)
                    or not isinstance(score, (float, int))
                    or not -1 <= score <= 1
                ):
                    raise ValueError("invalid validation score")
            expected_best = (
                max(candidates, key=lambda item: item[1]) if candidates else (None, None)
            )
            if (self.best_epoch, self.best_score) != expected_best:
                raise ValueError("best validation state does not match epoch history")
            if not isinstance(self.validation_seq_ids, list) or len(
                set(self.validation_seq_ids)
            ) != len(self.validation_seq_ids):
                raise ValueError("invalid validation IDs")
            if (
                config.validation_every_batches
                and len(self.validation_seq_ids) != config.validation_sample_batches
            ):
                raise ValueError("validation ID count does not match configuration")
            reports = [
                r for r in self.validation_history if r.get("stage_id", "legacy") == self.stage_id
            ]
            positions = [r["train_batches_seen"] for r in reports]
            if positions != sorted(set(positions)) or any(
                p > self.train_batches_seen for p in positions
            ):
                raise ValueError("validation history does not match training position")
            if any(r["validation_seq_ids"] != self.validation_seq_ids for r in reports):
                raise ValueError("validation history IDs changed")
            progress = TrainingProgress(config, emit=False)
            progress.restore_state(self.progress_state)
            ended = self.next_batch_index == 0 and progress.epoch == self.next_epoch - 1
            expected_batches = len(ids) if ended else self.next_batch_index
            if (
                progress.epoch != (self.next_epoch - 1 if ended else self.next_epoch)
                or progress.sequences != expected_batches
            ):
                raise ValueError("progress statistics do not match cursor")
            if progress.total.metric.blocks_seen != expected_batches:
                raise ValueError("progress statistics do not match completed batches")
            prior = (
                active[-2]["optimizer_steps"]
                if ended and len(active) > 1
                else (0 if ended else previous)
            )
            if self.optimizer_steps != prior + progress.total.updates:
                raise ValueError("optimizer statistics do not match epoch history")
            if self.scheduler_updates > self.optimizer_steps:
                raise ValueError("scheduler exceeds optimizer updates")
            for record in self.train_history:
                if not isinstance(record, dict) or not isinstance(record.get("stage_id"), str):
                    raise ValueError("invalid train history")
        except (KeyError, TypeError, AttributeError, OverflowError) as error:
            raise ValueError("invalid training state") from error


def check_resume_compatibility(
    state: TrainingState,
    *,
    training: TrainingConfig,
    train_source: dict,
    validation_source: dict | None,
) -> None:
    """Rejects changed data or settings before any resumed optimizer update."""
    saved_training = dict(state.training_config)
    saved_training.setdefault("loss", {"name": "mse"})
    previous = asdict(TrainingConfig.from_config(saved_training))
    mutable = {
        "device",
        "epochs",
        "mode",
        "optimizer_policy",
        "log_every_sequences",
        "loader",
        "checkpoint_every_batches",
        "train_history_every_batches",
        "profiling",
        "tuning",
        "distributed_timeout_seconds",
    }
    for name, value in asdict(training).items():
        if name not in mutable and value != previous[name]:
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
    prediction_masks: tuple[np.ndarray, ...] | None = None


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


def capture_rng_state() -> dict:
    """Captures RNG using tensors and primitives accepted by weights_only loading."""
    numpy_state = np.random.get_state()
    return dict(
        python=random.getstate(),
        numpy=(numpy_state[0], numpy_state[1].tolist(), *numpy_state[2:]),
        torch=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else [],
    )


def restore_rng_state(payload: Mapping) -> None:
    """Restores the RNG position after model construction and validation."""
    random.setstate(payload["python"])
    state = payload["numpy"]
    np.random.set_state((state[0], np.asarray(state[1], dtype=np.uint32), *state[2:]))
    torch.set_rng_state(payload["torch"].cpu())
    if payload.get("cuda"):
        if not torch.cuda.is_available():
            _logger.warning("CUDA RNG cannot be restored on the current CPU device")
        else:
            torch.cuda.set_rng_state_all(payload["cuda"])


class ScheduledAdamW(torch.optim.AdamW):
    """Advances a fixed-horizon schedule only when an optimizer update is committed."""

    def __init__(self, parameters, training: TrainingConfig):
        self.training_config = training
        self.schedule_updates = 0
        super().__init__(parameters, lr=training.learning_rate, weight_decay=training.weight_decay)
        self._set_lr()

    def _set_lr(self):
        config = self.training_config
        options = config.scheduler
        kind = options["kind"]
        fraction = (
            min(self.schedule_updates / options["decay_updates"], 1.0)
            if kind != "constant"
            else 0.0
        )
        multiplier = (
            1.0
            if kind == "constant"
            else (
                1.0 - fraction if kind == "linear" else (1.0 + math.cos(math.pi * fraction)) / 2.0
            )
        )
        value = (
            options["min_learning_rate"]
            + (config.learning_rate - options["min_learning_rate"]) * multiplier
        )
        for group in self.param_groups:
            group["lr"] = value
            group["weight_decay"] = config.weight_decay

    def step(self, closure=None):
        result = super().step(closure)
        self.schedule_updates += 1
        self._set_lr()
        return result

    def state_dict(self):
        return {**super().state_dict(), "schedule_updates": self.schedule_updates}

    def load_state_dict(self, state_dict):
        state = dict(state_dict)
        self.schedule_updates = _integer(state.pop("schedule_updates", 0), "schedule_updates")
        super().load_state_dict(state)
        self._set_lr()


def _clone_recurrent_state(network: nn.Module, state):
    """Uses the network protocol, preserving earlier tensor-state recipes."""
    clone = getattr(network, "clone_state", None)
    if clone is not None:
        return clone(state)
    if isinstance(state, torch.Tensor):
        return state.detach().clone()
    if isinstance(state, tuple):
        return tuple(_clone_recurrent_state(network, value) for value in state)
    raise TypeError("recurrent network must provide clone_state for its state type")


def _finite_recurrent_state(network: nn.Module, state) -> torch.Tensor:
    """Checks custom state through the network and legacy tensor state directly."""
    check = getattr(network, "state_isfinite", None)
    if check is not None:
        return check(state)
    if isinstance(state, torch.Tensor):
        return torch.isfinite(state).all()
    if isinstance(state, tuple):
        return torch.stack([_finite_recurrent_state(network, value) for value in state]).all()
    raise TypeError("recurrent network must provide state_isfinite for its state type")


def _flush_deferred_statistics(statistics, observations, *, max_norm: float) -> None:
    """Transfer CUDA chunk diagnostics together, then record them in update order."""
    if not observations:
        return
    normalized = [(*item, item[0]) if len(item) == 3 else item for item in observations]
    scalars = (
        torch.stack(
            [
                value.detach().to(dtype=torch.float64)
                for loss, _, norm, mse in normalized
                for value in (loss, norm, mse)
            ]
        )
        .cpu()
        .tolist()
    )
    for index, (_, elements, _, _) in enumerate(normalized):
        statistics.add_step(
            scalars[3 * index],
            elements,
            scalars[3 * index + 1],
            max_norm,
            mse=scalars[3 * index + 2],
        )


def _target_loss_weights(targets: torch.Tensor, *, name: str) -> torch.Tensor:
    """Return target weights for the selected weighted MSE objective."""
    magnitude = targets.clamp(-2, 2).abs()
    if name == "weighted_mse":
        return magnitude
    if name == "tail_weighted_mse":
        return torch.where(magnitude > 1, magnitude.square(), magnitude)
    raise ValueError("unknown loss name")


def _compute_training_losses(
    predictions: torch.Tensor, targets: torch.Tensor, *, name: str
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the selected-row objective and ordinary MSE for two targets."""
    if predictions.shape != targets.shape or predictions.ndim != 2 or predictions.shape[1] != 2:
        raise ValueError("expected selected predictions and targets with shape [N, 2]")
    if predictions.shape[0] == 0:
        raise ValueError("training loss requires selected rows")
    squared = (predictions - targets).square()
    mse = squared.mean()
    if name == "mse":
        return mse, mse
    weights = _target_loss_weights(targets, name=name)
    weighted = (weights * squared).sum(dim=0) / weights.sum(dim=0).clamp_min(1e-8)
    return weighted.mean(), mse


def fit_recurrent_batch(
    network: nn.Module,
    batches: tuple[SequenceBatch, ...],
    *,
    optimizer: torch.optim.Optimizer,
    training: TrainingConfig,
    collect_predictions: bool = True,
    epoch: int = 0,
) -> BatchTrainingResult:
    """Trains a group of batches, committing only finite complete-chunk attempts."""
    from .progress import TrainingStatistics

    if not batches:
        raise ValueError("training requires a nonempty group")
    for batch in batches:
        batch.validate()
        if batch.targets is None:
            raise ValueError("training requires targets")
    state_network = getattr(network, "module", network)
    runtime = getattr(network, "distributed_runtime", None)
    distributed = runtime is not None and runtime.world_size > 1
    dummy = bool(getattr(network, "is_dummy", False))
    device = next(network.parameters()).device
    if isinstance(batches, PreparedTrainingGroup):
        x, target = batches.features, batches.targets
    else:
        with torch.profiler.record_function("hft.prepare_and_h2d"):
            x = torch.from_numpy(np.stack([batch.features for batch in batches])).to(device)
            target = torch.from_numpy(np.stack([batch.targets for batch in batches])).to(device)
    cpu_selected = np.stack([batch.need_prediction for batch in batches])
    if dummy:
        cpu_selected = np.zeros_like(cpu_selected)
    selected_all = (
        batches.selected
        if isinstance(batches, PreparedTrainingGroup) and not dummy
        else torch.from_numpy(cpu_selected).to(device)
    )
    saved_predictions = (
        torch.full((*x.shape[:2], 2), float("nan"), device=device) if collect_predictions else None
    )
    statistics = TrainingStatistics()
    deferred_statistics = []
    hidden = state_network.initial_state(len(batches))

    def all_true(value):
        return runtime.all_true(value) if distributed else bool(value)

    def zero_backward():
        # Touch all parameters to drain DDP's reducer without traversing a bad graph.
        value = sum(
            parameter.reshape(-1)[0] * 0
            for parameter in state_network.parameters()
            if parameter.requires_grad
        )
        value.backward()

    for start in range(0, x.shape[1], training.chunk_length):
        stop = min(start + training.chunk_length, x.shape[1])
        hidden_before = _clone_recurrent_state(state_network, hidden)
        rng_before = capture_rng_state()
        local_elements = int(cpu_selected[:, start:stop].sum()) * 2
        global_elements = local_elements
        if distributed:
            global_elements = int(
                runtime.sum_tensor(torch.tensor(local_elements, device=device)).item()
            )
        length = stop - start
        max_retries = (
            training.stability["retry_max_attempts"]
            if training.stability["mode"] == "retry_shorter"
            else 0
        )
        successful = False
        last_state = None
        reason = None
        for attempt in range(max_retries + 1):
            if saved_predictions is not None:
                saved_predictions[:, start:stop] = float("nan")
            if attempt:
                restore_rng_state(rng_before)
            optimizer.zero_grad(set_to_none=True)
            attempt_state = _clone_recurrent_state(state_network, hidden_before)
            local_loss_sum = torch.zeros((), device=device)
            local_mse_sum = torch.zeros((), device=device)
            weighted_denominator = None
            if training.loss["name"] != "mse" and global_elements:
                weights = _target_loss_weights(
                    target[:, start:stop][selected_all[:, start:stop]],
                    name=training.loss["name"],
                )
                weighted_denominator = weights.sum(dim=0)
                if distributed:
                    weighted_denominator = runtime.sum_tensor(weighted_denominator)
                weighted_denominator = weighted_denominator.clamp_min(1e-8)
            failure = None
            for part in range(start, stop, length):
                part_stop = min(part + length, stop)
                with (
                    torch.set_grad_enabled(global_elements > 0),
                    torch.profiler.record_function("hft.forward"),
                ):
                    output, next_state = network(x[:, part:part_stop], attempt_state)
                if saved_predictions is not None:
                    saved_predictions[:, part:part_stop] = output.detach()
                finite_output = torch.isfinite(output).all()
                finite_state = _finite_recurrent_state(state_network, next_state)
                finite = all_true(finite_output & finite_state)
                if not finite:
                    failure = "nonfinite_output_or_state"
                    if global_elements:
                        zero_backward()
                    break
                attempt_state = state_network.detach_state(next_state)
                mask = selected_all[:, part:part_stop]
                if global_elements:
                    selected_output = output[mask]
                    selected_target = target[:, part:part_stop][mask]
                    squared = (selected_output - selected_target).square()
                    mse_sum = squared.sum()
                    if training.loss["name"] != "mse":
                        numerator = (
                            _target_loss_weights(selected_target, name=training.loss["name"])
                            * squared
                        ).sum(dim=0)
                        local_sum = (numerator / weighted_denominator).mean() * global_elements
                    else:
                        local_sum = mse_sum
                    if not all_true(torch.isfinite(local_sum) & torch.isfinite(mse_sum)):
                        failure = "nonfinite_loss"
                        zero_backward()
                        break
                    local_loss_sum += local_sum.detach()
                    local_mse_sum += mse_sum.detach()
                    if local_elements:
                        loss = local_sum * (
                            (runtime.world_size if distributed else 1) / global_elements
                        )
                        with torch.profiler.record_function("hft.backward"):
                            loss.backward()
                    else:
                        zero_backward()
            if failure is None:
                last_state = attempt_state
                if global_elements:
                    gradients = [
                        parameter.grad
                        for parameter in network.parameters()
                        if parameter.grad is not None
                    ]
                    finite_gradients = (
                        torch.stack(
                            [torch.isfinite(gradient).all() for gradient in gradients]
                        ).all()
                        if gradients
                        else torch.tensor(True, device=device)
                    )
                    if not all_true(finite_gradients):
                        failure = "nonfinite_gradient"
                    else:
                        gradient_norm = _clip_grad_norm_float64_(
                            network.parameters(), training.gradient_clip
                        )
                        if not all_true(torch.isfinite(gradient_norm)):
                            failure = "nonfinite_gradient_norm"
                if failure is None:
                    if global_elements:
                        with torch.profiler.record_function("hft.optimizer"):
                            optimizer.step()
                        loss_value = local_loss_sum / max(local_elements, 1)
                        mse_value = local_mse_sum / max(local_elements, 1)
                        if device.type == "cuda":
                            deferred_statistics.append(
                                (
                                    loss_value.detach(),
                                    local_elements,
                                    gradient_norm.detach(),
                                    mse_value.detach(),
                                )
                            )
                        else:
                            statistics.add_step(
                                float(loss_value),
                                local_elements,
                                float(gradient_norm),
                                training.gradient_clip,
                                mse=float(mse_value),
                            )
                        if _logger.isEnabledFor(logging.DEBUG):
                            _logger.debug(
                                "Recurrent chunk: epoch=%d seq_ix=%s start=%d stop=%d "
                                "loss=%.6g grad_norm=%.6g",
                                epoch,
                                batches[0].seq_ix
                                if len(batches) == 1
                                else [batch.seq_ix for batch in batches],
                                start,
                                stop,
                                float(local_loss_sum / max(local_elements, 1)),
                                float(gradient_norm),
                            )
                    hidden = attempt_state
                    successful = True
                    if attempt:
                        statistics.add_event(
                            dict(
                                epoch=epoch,
                                seq_ix=[batch.seq_ix for batch in batches],
                                start=start,
                                stop=stop,
                                reason="retry_succeeded",
                                attempt=attempt,
                                chunk_length=length,
                            )
                        )
                    break
            reason = failure
            optimizer.zero_grad(set_to_none=True)
            if training.stability["mode"] == "raise":
                raise ValueError(f"{failure}: epoch={epoch}, chunk=[{start},{stop})")
            minimum = training.stability["retry_min_chunk_length"]
            smaller = max(minimum, length // 2)
            if attempt >= max_retries or smaller >= length:
                break
            statistics.add_event(
                dict(
                    epoch=epoch,
                    seq_ix=[batch.seq_ix for batch in batches],
                    start=start,
                    stop=stop,
                    reason=failure,
                    attempt=attempt,
                    chunk_length=length,
                )
            )
            length = smaller
        if not successful:
            if saved_predictions is not None:
                saved_predictions[:, start:stop] = float("nan")
            reset = last_state is None
            hidden = state_network.initial_state(len(batches)) if reset else last_state
            statistics.add_skip(
                reason or "nonfinite",
                dict(
                    epoch=epoch,
                    seq_ix=[batch.seq_ix for batch in batches],
                    start=start,
                    stop=stop,
                    reason=reason,
                    chunk_length=length,
                    attempt=attempt,
                ),
                state_reset=reset,
            )
            optimizer.zero_grad(set_to_none=True)
        hidden = state_network.detach_state(hidden)
    with torch.profiler.record_function("hft.d2h"):
        predictions = (
            tuple(saved_predictions.detach().cpu().numpy())
            if saved_predictions is not None
            else None
        )
    masks = (
        tuple(np.isfinite(value).all(axis=1) for value in predictions)
        if predictions is not None
        else None
    )
    _flush_deferred_statistics(statistics, deferred_statistics, max_norm=training.gradient_clip)
    return BatchTrainingResult(predictions, statistics, masks)


def fit(
    model: "PyTorchModel",
    train_data: Iterable[SequenceBatch],
    *,
    val_data: Iterable[SequenceBatch] | None = None,
    training: TrainingConfig,
    checkpoint_dir: Path | None = None,
) -> "PyTorchModel":
    """Fits or continues a training stage with independent observation/checkpoint cadence."""
    from hft.evaluation.evaluator import evaluate_validation

    from .progress import TrainingProgress, TrainingStatistics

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
    mode = training.mode
    if mode == "auto":
        mode = "resume" if model._resume_state is not None else "fresh"
    resume = model._resume_state if mode == "resume" else None
    if mode == "resume" and resume is None:
        raise ValueError("resume requires a checkpoint with training_state")
    if mode == "finetune" and not model.fitted:
        raise ValueError("finetune requires a fitted or loaded model")
    if training.optimizer_policy == "restore" and getattr(model, "_resume_payload", None) is None:
        raise ValueError("optimizer restore requested but checkpoint has no optimizer state")
    monitoring = training.validation_every_batches > 0
    if monitoring and (not isinstance(val_data, SequenceDataset) or checkpoint_dir is None):
        raise ValueError("mini-validation requires val_data SequenceDataset and checkpoint_dir")
    checkpointing = checkpoint_dir is not None
    if resume is not None and not checkpointing:
        raise ValueError("loaded checkpoint requires a new checkpoint_dir")
    root = Path(checkpoint_dir).resolve() if checkpoint_dir is not None else None
    origin = model._checkpoint_origin
    if (
        root is not None
        and origin is not None
        and (root == origin.parent or root == origin or origin in root.parents)
    ):
        raise ValueError("continuation must use a new checkpoint directory")
    if root is not None and root.exists() and (not root.is_dir() or any(root.iterdir())):
        raise FileExistsError(f"checkpoint directory already contains a run: {root}")
    train_source = describe_source(train_data) if checkpointing else None
    validation_source = describe_source(val_data) if checkpointing else None
    if checkpointing and not isinstance(train_data, SequenceDataset):
        raise ValueError("checkpoint training requires SequenceDataset")
    if train_source is not None and not train_source["sequence_ids"]:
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
    runtime = DistributedRuntime.from_config(training)
    if resume is not None and getattr(resume, "world_size", 1) != runtime.world_size:
        runtime.close()
        raise ValueError("resume requires the same distributed world_size; use finetune")
    try:
        device = torch.device(runtime.device)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise ValueError("requested CUDA device is unavailable")
        model.network.to(device)
        if mode == "fresh":
            model.reset_parameters(training.seed)
        elif mode == "finetune":
            torch.manual_seed(training.seed)
        if mode != "resume":
            random.seed(training.seed + runtime.rank)
            np.random.seed((training.seed + runtime.rank) % 2**32)
            torch.manual_seed(training.seed + runtime.rank)
        if mode == "fresh":
            model.history, model.train_history, model.validation_history = [], [], []
            model.stage_id, model.provenance = "stage-0001", {}
        elif mode == "finetune":
            parent = dict(
                stage_id=model.stage_id,
                artifact=str(getattr(model, "_artifact_origin", origin))
                if getattr(model, "_artifact_origin", origin)
                else None,
                training=deepcopy(
                    model.__dict__.pop(
                        "_parent_training_config", model.resolved_config.get("training", {})
                    )
                ),
            )
            model.provenance = {"parent": parent, "ancestors": deepcopy(model.provenance)}
            stages = {model.stage_id} | {
                getattr(record, "stage_id", "legacy") for record in model.history
            }
            stages.update(
                record.get("stage_id") for record in model.train_history + model.validation_history
            )
            ancestry = [model.provenance]
            while ancestry:
                item = ancestry.pop()
                if isinstance(item, dict):
                    stages.add(item.get("stage_id"))
                    ancestry.extend(item.values())
            number = 1
            while f"stage-{number:04d}" in stages:
                number += 1
            model.stage_id = f"stage-{number:04d}"
        else:
            model.history = [EpochRecord(**record) for record in deepcopy(resume.history)]
            model.validation_history = deepcopy(resume.validation_history)
            model.train_history = deepcopy(resume.train_history)
            model.stage_id, model.provenance = resume.stage_id, deepcopy(resume.provenance)
        if mode != "resume" and training.tuning["enabled"]:
            training, report = tune_training(model, train_data, training)
            model.resolved_config["tuning_report"] = report
        if mode != "resume" and training.profiling["enabled"]:
            model.resolved_config["profiling_report"] = profile_training(
                model, train_data, training
            )
        optimizer = ScheduledAdamW(model.network.parameters(), training)
        payload = getattr(model, "_resume_payload", None)
        if payload is not None and "parameter_names" in payload:
            payload = _validate_resume_payload(payload, model.network)
            if mode == "resume" and any(
                payload["optimizer"]["param_groups"][0][name] != optimizer.param_groups[0][name]
                for name in ("lr", "weight_decay")
            ):
                raise ValueError("optimizer hyperparameters differ from training configuration")
            payload = _normalize_legacy_resume_payload(
                payload, resume.optimizer_steps if resume else 0
            )
        restore_optimizer = training.optimizer_policy == "restore" or (
            training.optimizer_policy == "auto" and mode == "resume" and payload is not None
        )
        if restore_optimizer:
            if payload is None or "optimizer" not in payload:
                raise ValueError(
                    "optimizer restore requested but checkpoint has no optimizer state"
                )
            optimizer.load_state_dict(payload["optimizer"])
            if mode == "finetune":
                optimizer.schedule_updates = 0
                optimizer._set_lr()
        elif mode == "resume" and payload is None:
            _logger.warning(
                "Legacy checkpoint continuation uses a fresh AdamW; optimizer/RNG were not saved"
            )
        model._execution_network = runtime.wrap_network(model.network)
        progress = TrainingProgress(
            training, emit=bool(training.log_every_sequences) and runtime.is_primary
        )
        model.fitted = False
        model.selected_epoch = resume.best_epoch if resume is not None else None
        best_score = resume.best_score if resume is not None else None
        best_weights = model._resume_best_weights if resume is not None else None
        baseline = deepcopy(resume.baseline_validation) if resume is not None else None
        train_batches_seen = resume.train_batches_seen if resume is not None else 0
        optimizer_steps = resume.optimizer_steps if resume is not None else 0
        first_epoch = resume.next_epoch if resume is not None else 1
        first_batch = resume.next_batch_index if resume is not None else 0
        if resume is not None:
            restored_progress = deepcopy(resume.progress_state)
            interval = training.log_every_sequences
            restored_progress["next_log_batch"] = (
                (restored_progress["sequences"] // interval + 1) * interval if interval else None
            )
            progress.restore_state(restored_progress)
        model.resolved_config = {
            **model.resolved_config,
            "model": {
                "_target_": f"{type(model).__module__}.{type(model).__qualname__}",
                **model.architecture,
            },
            "training": asdict(training),
        }

        # Histories retain their previous stage. The cursor and RNG remain stage-local.
        def validation(data, epoch, scope):
            report = None
            if runtime.is_primary:
                report = evaluate_validation(
                    model,
                    data,
                    epoch=epoch,
                    train_batches_seen=train_batches_seen,
                    artifact=root / f"batch-{train_batches_seen:010d}" if root else None,
                    scope=scope,
                    training=training,
                    device=device,
                )
                report["stage_id"] = model.stage_id
                if (
                    scope == "mini"
                    or checkpointing
                    or not training.log_every_sequences
                    or epoch == 0
                ):
                    TrainingProgress.validation(report)
            return runtime.broadcast_object(report)

        def weight_snapshot():
            return {
                key: value.detach().cpu().clone()
                for key, value in model.network.state_dict().items()
            }

        if mode == "finetune" and val_data is not None:
            baseline = validation(
                val_data,
                0,
                "limited" if getattr(val_data, "max_sequences", None) is not None else "full",
            )
            best_score, best_weights, model.selected_epoch = (
                baseline["weighted_pearson"],
                weight_snapshot(),
                0,
            )
        if resume is not None and payload is not None:
            rng = payload["rng"]
            if "ranks" in rng:
                rng = rng["ranks"][runtime.rank]
            restore_rng_state(rng)
        model._resume_state = None
        last_checkpoint = None
        current_history = [
            record for record in model.train_history if record.get("stage_id") == model.stage_id
        ]
        last_history_batch = current_history[-1]["train_batches_seen"] if current_history else 0
        recent = []
        unstable = False

        def history_record(force=False):
            nonlocal last_history_batch
            if train_batches_seen == last_history_batch:
                return
            if (
                not force
                and train_batches_seen // training.train_history_every_batches
                == last_history_batch // training.train_history_every_batches
            ):
                return
            total = progress.total
            metrics = (
                total.metric.result()
                if total.metric.selected_rows
                else {"t0": None, "t1": None, "weighted_pearson": None}
            )
            model.train_history.append(
                dict(
                    stage_id=model.stage_id,
                    epoch=progress.epoch,
                    start_batch=last_history_batch,
                    train_batches_seen=train_batches_seen,
                    optimizer_steps=optimizer_steps,
                    learning_rate=optimizer.param_groups[0]["lr"],
                    training_mse=total.mse_total / total.elements if total.elements else None,
                    training_loss=total.loss_total / total.elements if total.elements else None,
                    scope="epoch_to_date",
                    metrics=metrics,
                    statistics=total.to_state(),
                    unstable=unstable,
                    elapsed_seconds=perf_counter() - progress.started,
                )
            )
            last_history_batch = train_batches_seen

        def checkpoint(epoch, batch_index, *, mini_report=None, full_report=None):
            nonlocal last_checkpoint
            if not checkpointing or last_checkpoint == train_batches_seen:
                return
            rank_rng = capture_rng_state()
            rngs = runtime.gather_rng(rank_rng)
            if runtime.is_primary:
                state = TrainingState(
                    next_epoch=epoch,
                    next_batch_index=batch_index,
                    next_seq_ix=train_source["sequence_ids"][batch_index]
                    if epoch <= training.epochs
                    else None,
                    train_batches_seen=train_batches_seen,
                    optimizer_steps=optimizer_steps,
                    training_config=asdict(training),
                    train_source=train_source,
                    validation_source=validation_source,
                    validation_seq_ids=list(monitor.sequence_ids) if monitor is not None else [],
                    validation_sample_seed=training.validation_sample_seed,
                    progress_state=progress.to_state(),
                    history=[asdict(record) for record in model.history],
                    validation_history=deepcopy(model.validation_history),
                    best_score=best_score,
                    best_epoch=model.selected_epoch if best_score is not None else None,
                    format_version=3,
                    continuation_mode="restore_optimizer",
                    stage_id=model.stage_id,
                    train_history=deepcopy(model.train_history),
                    provenance=deepcopy(model.provenance),
                    baseline_validation=baseline,
                    world_size=runtime.world_size,
                    scheduler_updates=optimizer.schedule_updates,
                )
                model._training_payload = dict(
                    optimizer=optimizer.state_dict(),
                    rng={"ranks": rngs} if runtime.world_size > 1 else rank_rng,
                )
                model._save_checkpoint(
                    root / f"batch-{train_batches_seen:010d}",
                    state,
                    validation_report=mini_report,
                    full_validation_report=full_report,
                    best_weights=best_weights if best_score is not None else None,
                )
            runtime.barrier()
            last_checkpoint = train_batches_seen

        for epoch in range(first_epoch, training.epochs + 1):
            model.network.train()
            start_batch = first_batch if epoch == first_epoch else 0
            if not (resume is not None and epoch == first_epoch and start_batch > 0):
                progress.start_epoch(epoch)
            if resume is None and epoch == 1 and monitor is not None:
                report = validation(monitor, epoch, "mini")
                model.validation_history.append(report)
                checkpoint(epoch, 0, mini_report=report)
            seen = set()
            pending_mini = None
            if isinstance(train_data, SequenceDataset) and training.loader["num_workers"]:
                epoch_data = train_data.loader(
                    start_batch=start_batch,
                    num_workers=training.loader["num_workers"],
                    prefetch_factor=training.loader["prefetch_factor"],
                )
            else:
                epoch_data = train_data.iter_from(start_batch) if start_batch else train_data
            groups = iter_training_groups(
                epoch_data,
                training.batch_size,
                validation_every_batches=training.validation_every_batches,
                train_batches_seen=train_batches_seen,
            )
            if device.type == "cuda" and training.loader["prefetch_groups"]:
                if runtime.world_size > 1:
                    groups = iter_rank_training_groups(groups, runtime)
                groups = iter_prepared_training_groups(
                    groups,
                    device,
                    pin_memory=training.loader["pin_memory"],
                    prefetch_groups=training.loader["prefetch_groups"],
                )
            batch_index = start_batch
            for prepared in groups:
                batches = getattr(prepared, "global_batches", None) or prepared
                for batch in batches:
                    model.validate_batch(batch)
                    if model.feature_columns is None and batch.feature_columns is not None:
                        model.feature_columns = tuple(batch.feature_columns)
                    if batch.seq_ix in seen:
                        raise ValueError("duplicate training sequence ID")
                    seen.add(batch.seq_ix)
                    if batch.targets is None:
                        raise ValueError("training requires targets")
                if getattr(prepared, "global_batches", None) is not None:
                    local, dummy = prepared, prepared.is_dummy
                else:
                    local, dummy = runtime.local_group(batches)
                if hasattr(model._execution_network, "is_dummy"):
                    model._execution_network.is_dummy = dummy
                result = model.fit_batch(
                    local,
                    optimizer=optimizer,
                    training=training,
                    collect_predictions=True,
                    epoch=epoch,
                )
                if runtime.world_size > 1:
                    pieces = runtime.gather_objects(None if dummy else result)
                    present = [item for item in pieces if item is not None]
                    stats = TrainingStatistics()
                    for item in present:
                        stats.loss_total += item.statistics.loss_total
                        stats.mse_total += item.statistics.mse_total
                        stats.elements += item.statistics.elements
                        stats.grad_norm_max = max(
                            stats.grad_norm_max, item.statistics.grad_norm_max
                        )
                    leader = present[0].statistics
                    for name in (
                        "updates",
                        "clipped_updates",
                        "attempts",
                        "skipped_updates",
                        "state_resets",
                        "skip_reasons",
                        "events",
                        "dropped_events",
                    ):
                        setattr(stats, name, deepcopy(getattr(leader, name)))
                    predictions, masks = [], []
                    for index in range(len(batches)):
                        rank, offset = index % runtime.world_size, index // runtime.world_size
                        item = pieces[rank]
                        predictions.append(item.predictions[offset])
                        masks.append(
                            item.prediction_masks[offset]
                            if item.prediction_masks is not None
                            else np.isfinite(item.predictions[offset]).all(axis=1)
                        )
                    result = BatchTrainingResult(tuple(predictions), stats, tuple(masks))
                optimizer_steps += result.statistics.updates
                progress.add_batch(batches, result)
                train_batches_seen += len(batches)
                batch_index += len(batches)
                recent.extend(
                    [False] * result.statistics.updates + [True] * result.statistics.skipped_updates
                )
                recent = recent[-1000:]
                now_unstable = len(recent) >= 100 and sum(recent) / len(recent) > 0.05
                if now_unstable and not unstable and runtime.is_primary:
                    _logger.warning(
                        "Unstable training: more than 5%% skipped updates in recent attempts"
                    )
                unstable |= now_unstable
                if result.statistics.skipped_updates and runtime.is_primary:
                    _logger.warning(
                        "Skipped %d updates: %s",
                        result.statistics.skipped_updates,
                        result.statistics.skip_reasons,
                    )
                history_record()
                pending_mini = None
                if (
                    monitor is not None
                    and train_batches_seen % training.validation_every_batches == 0
                ):
                    pending_mini = validation(monitor, epoch, "mini")
                    model.validation_history.append(pending_mini)
                last_batch = checkpointing and batch_index == len(train_source["sequence_ids"])
                due_batches = bool(
                    training.checkpoint_every_batches
                    and train_batches_seen // training.checkpoint_every_batches
                    > (last_checkpoint or 0) // training.checkpoint_every_batches
                )
                due = runtime.broadcast_object(
                    bool(pending_mini is not None or due_batches) if runtime.is_primary else None
                )
                if due and not last_batch:
                    checkpoint(epoch, batch_index, mini_report=pending_mini)
            if not seen:
                raise ValueError("empty training dataset or no training targets")
            unstable |= progress.total.updates == 0 and progress.total.skipped_updates > 0
            history_record(force=True)
            progress.finish_interval()
            model.fitted = True
            report = (
                validation(
                    val_data,
                    epoch,
                    "limited" if getattr(val_data, "max_sequences", None) is not None else "full",
                )
                if val_data is not None
                else None
            )
            total = progress.total
            model.history.append(
                EpochRecord(
                    epoch,
                    total.mse_total / total.elements if total.elements else None,
                    report,
                    optimizer_steps,
                    model.stage_id,
                    unstable,
                    total.loss_total / total.elements if total.elements else None,
                )
            )
            if report is None or best_score is None or report["weighted_pearson"] > best_score:
                if report is not None:
                    best_score = report["weighted_pearson"]
                best_weights, model.selected_epoch = weight_snapshot(), epoch
            progress.finish_epoch(report, model.selected_epoch)
            checkpoint(epoch + 1, 0, mini_report=pending_mini, full_report=report)
        if best_weights is not None:
            model.network.cpu().load_state_dict(best_weights)
        else:
            model.network.cpu()
        model.network.eval()
        model.fitted = True
        model.unstable = unstable
        # Selected best weights may differ from the final optimizer position.
        model._resume_payload = model._training_payload = None
    except (RuntimeError, AssertionError):
        model.fitted = False
        raise
    except Exception:
        model.fitted = False
        raise
    finally:
        model.__dict__.pop("_execution_network", None)
        runtime.close()
    return model


class DistributedRuntime:
    """Owns the process-group lifecycle and common global-group collectives."""

    def __init__(self, *, device, rank=0, world_size=1, local_rank=0, owns_group=False):
        self.device = torch.device(device)
        self.rank = rank
        self.world_size = world_size
        self.local_rank = local_rank
        self.owns_group = owns_group

    @property
    def is_primary(self) -> bool:
        return self.rank == 0

    @classmethod
    def from_config(cls, training: TrainingConfig) -> "DistributedRuntime":
        """Uses one torchrun process per device and a bounded process-group timeout."""
        import os
        from datetime import timedelta

        import torch.distributed as distributed

        device = torch.device(training.device)
        if training.strategy == "single":
            return cls(device=device)
        if training.strategy != "ddp":
            raise ValueError("strategy must be single or ddp")
        if not distributed.is_available():
            raise ValueError("this PyTorch build does not support distributed training")
        if not distributed.is_initialized() and any(
            name not in os.environ for name in ("RANK", "LOCAL_RANK", "WORLD_SIZE")
        ):
            raise ValueError("DDP requires torchrun or an initialized process group")
        try:
            rank = (
                distributed.get_rank() if distributed.is_initialized() else int(os.environ["RANK"])
            )
            world_size = (
                distributed.get_world_size()
                if distributed.is_initialized()
                else int(os.environ["WORLD_SIZE"])
            )
            local_rank = int(os.environ.get("LOCAL_RANK", rank))
        except (KeyError, ValueError) as error:
            raise ValueError("invalid torchrun rank environment") from error
        if world_size < 2 or rank < 0 or rank >= world_size or local_rank < 0:
            raise ValueError("DDP requires at least two valid torchrun ranks")
        if device.type == "cuda":
            if not torch.cuda.is_available() or local_rank >= torch.cuda.device_count():
                raise ValueError("torchrun local rank has no available CUDA device")
            device = torch.device("cuda", local_rank)
            torch.cuda.set_device(device)
            backend = "nccl"
            if not distributed.is_nccl_available():
                raise ValueError("CUDA DDP requires NCCL support")
        elif device.type == "cpu":
            backend = "gloo"
        else:
            raise ValueError("DDP supports CPU/Gloo and CUDA/NCCL devices")
        owns_group = not distributed.is_initialized()
        if owns_group:
            distributed.init_process_group(
                backend=backend,
                rank=rank,
                world_size=world_size,
                timeout=timedelta(seconds=getattr(training, "distributed_timeout_seconds", 3600)),
            )
        elif distributed.get_backend() != backend:
            raise ValueError("existing process group backend does not match training device")
        return cls(
            device=device,
            rank=rank,
            world_size=world_size,
            local_rank=local_rank,
            owns_group=owns_group,
        )

    def wrap_network(self, network: nn.Module) -> nn.Module:
        """Keeps the ordinary network available for checkpointing and validation."""
        if self.world_size == 1:
            return network
        return _DistributedNetwork(network, self)

    def local_group(self, batches: tuple) -> tuple[tuple, bool]:
        """Shards one global group of batches without padding real observations."""
        if not batches:
            raise ValueError("cannot distribute an empty global group of batches")
        if isinstance(batches, PreparedTrainingGroup):
            indices = list(range(self.rank, len(batches), self.world_size))
            return (batches.select(indices), False) if indices else (batches.select([0]), True)
        local = tuple(batches[self.rank :: self.world_size])
        return (local, False) if local else ((batches[0],), True)

    def all_true(self, value: bool) -> bool:
        import torch.distributed as distributed

        flag = torch.tensor(int(value), dtype=torch.int32, device=self.device)
        if self.world_size > 1:
            distributed.all_reduce(flag, op=distributed.ReduceOp.MIN)
        return bool(flag.item())

    def sum_tensor(self, value: torch.Tensor) -> torch.Tensor:
        import torch.distributed as distributed

        result = value.detach().to(self.device).clone()
        if self.world_size > 1:
            distributed.all_reduce(result, op=distributed.ReduceOp.SUM)
        return result

    def gather_objects(self, value) -> list:
        """Collects rank-ordered metadata on every rank at a common boundary."""
        import torch.distributed as distributed

        if self.world_size == 1:
            return [value]
        values = [None] * self.world_size
        distributed.all_gather_object(values, value)
        return values

    def gather_rng(self, local_rng) -> list | None:
        values = self.gather_objects(local_rng)
        return values if self.is_primary else None

    def broadcast_object(self, value):
        import torch.distributed as distributed

        values = [value if self.is_primary else None]
        if self.world_size > 1:
            distributed.broadcast_object_list(values, src=0)
        return values[0]

    def barrier(self) -> None:
        import torch.distributed as distributed

        if self.world_size > 1:
            distributed.barrier()

    def close(self) -> None:
        """Destroys only a process group created by this runtime."""
        import torch.distributed as distributed

        if self.owns_group and distributed.is_initialized():
            distributed.destroy_process_group()
            self.owns_group = False


class _DistributedNetwork(nn.Module):
    """Adapts DDP forward while preserving the raw network's state protocol."""

    def __init__(self, network: nn.Module, runtime: DistributedRuntime):
        super().__init__()
        from torch.nn.parallel import DistributedDataParallel

        self.distributed_runtime = runtime
        self.is_dummy = False
        options = {"device_ids": [runtime.local_rank]} if runtime.device.type == "cuda" else {}
        self.ddp = DistributedDataParallel(network, **options)

    @property
    def module(self) -> nn.Module:
        return self.ddp.module

    def initial_state(self, batch_size):
        return self.module.initial_state(batch_size)

    def detach_state(self, state):
        return self.module.detach_state(state)

    def clone_state(self, state):
        return self.module.clone_state(state)

    def state_isfinite(self, state):
        return self.module.state_isfinite(state)

    def forward(self, *args, **kwargs):
        return self.ddp(*args, **kwargs)


class PreparedTrainingGroup(tuple):
    """Keeps the tuple recipe contract and one prepared tensor per group of batches."""

    def __new__(cls, batches, *, features, targets, selected):
        result = super().__new__(cls, batches)
        result.features = features
        result.targets = targets
        result.selected = selected
        result.global_batches = getattr(batches, "global_batches", None)
        result.is_dummy = getattr(batches, "is_dummy", False)
        return result

    def select(self, indices) -> "PreparedTrainingGroup":
        """Selects rank-local batches and their already prepared device tensors."""
        return type(self)(
            [self[index] for index in indices],
            features=self.features[indices],
            targets=self.targets[indices],
            selected=self.selected[indices],
        )


class _RankTrainingGroup(tuple):
    """Carries global observation metadata alongside a rank-local CPU group."""


def iter_rank_training_groups(groups, runtime):
    """Shards before H2D to avoid copying the full global group to every GPU."""
    for batches in groups:
        local, dummy = runtime.local_group(batches)
        result = _RankTrainingGroup(local)
        result.global_batches, result.is_dummy = batches, dummy
        yield result


def iter_prepared_training_groups(
    groups: Iterable[tuple[SequenceBatch, ...]],
    device,
    *,
    pin_memory: bool = True,
    prefetch_groups: int = 2,
) -> Iterator[PreparedTrainingGroup]:
    """Overlaps bounded host preparation and CUDA copies with the current group.

    Host iteration belongs to one worker. At most two groups of batches retain
    pinned host buffers, and each copy records an event before device consumption.
    """
    from collections import deque
    from concurrent.futures import ThreadPoolExecutor

    _integer(prefetch_groups, "prefetch_groups")
    if prefetch_groups > 2:
        raise ValueError("prefetch_groups must not exceed two")
    device = torch.device(device)
    source = iter(groups)

    def prepare_next():
        with torch.profiler.record_function("hft.read"):
            batches = next(source, None)
        if batches is None:
            return None
        for batch in batches:
            batch.validate()
            if batch.targets is None:
                raise ValueError("training requires targets")
        with torch.profiler.record_function("hft.prepare"):
            features = torch.from_numpy(np.stack([batch.features for batch in batches]))
            targets = torch.from_numpy(np.stack([batch.targets for batch in batches]))
            selected = torch.from_numpy(np.stack([batch.need_prediction for batch in batches]))
            if device.type == "cuda" and pin_memory:
                features, targets, selected = (
                    tensor.pin_memory() for tensor in (features, targets, selected)
                )
        return PreparedTrainingGroup(batches, features=features, targets=targets, selected=selected)

    def transfer(host, stream=None):
        context = torch.cuda.stream(stream) if stream is not None else None
        if context is not None:
            context.__enter__()
        try:
            with torch.profiler.record_function("hft.h2d"):
                prepared = PreparedTrainingGroup(
                    host,
                    features=host.features.to(device, non_blocking=pin_memory),
                    targets=host.targets.to(device, non_blocking=pin_memory),
                    selected=host.selected.to(device, non_blocking=pin_memory),
                )
            event = None
            if stream is not None:
                event = torch.cuda.Event()
                event.record(stream)
            return prepared, host, event
        finally:
            if context is not None:
                context.__exit__(None, None, None)

    if not prefetch_groups:
        while (host := prepare_next()) is not None:
            yield transfer(host)[0]
        return
    stream = torch.cuda.Stream(device=device) if device.type == "cuda" else None
    pending, ready = deque(), deque()
    exhausted = False
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="hft-prefetch") as worker:
        try:
            pending.extend(worker.submit(prepare_next) for _ in range(prefetch_groups))
            while pending or ready:
                while pending and len(ready) < prefetch_groups:
                    host = pending.popleft().result()
                    if host is None:
                        exhausted = True
                        continue
                    ready.append(transfer(host, stream))
                if not ready:
                    break
                prepared, host, event = ready.popleft()
                if event is not None:
                    current = torch.cuda.current_stream(device)
                    current.wait_event(event)
                    for tensor in (prepared.features, prepared.targets, prepared.selected):
                        tensor.record_stream(current)
                if not exhausted:
                    pending.append(worker.submit(prepare_next))
                yield prepared
                # The host reference remains alive until its transfer is complete.
                if event is not None:
                    event.synchronize()
                del host
        finally:
            for future in pending:
                future.cancel()
            if stream is not None:
                stream.synchronize()


def _probe_rng_state() -> dict:
    import random

    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state().clone(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def _restore_probe_rng(state: dict) -> None:
    import random

    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])


def _probe_options(options: Mapping) -> tuple[int, int, int]:
    warmup = options.get("warmup_groups", 1)
    active = options.get("active_groups", 3)
    repeats = options.get("repeats", 3)
    for name, value, minimum in (
        ("warmup_groups", warmup, 0),
        ("active_groups", active, 1),
        ("repeats", repeats, 1),
    ):
        _integer(value, name, minimum)
    return warmup, active, repeats


def _probe_source(data: Iterable[SequenceBatch], size: int) -> tuple[SequenceBatch, ...]:
    if iter(data) is data:
        raise ValueError("performance probes require a re-iterable source")
    batches = tuple(islice(iter(data), size))
    if not batches:
        raise ValueError("performance probes require nonempty training data")
    return batches


def _measure_training_candidate(
    model, batches, training, options, *, profiler=None, source=None
) -> dict:
    """Measures actual fit_batch, backward and AdamW using independent model copies."""
    from statistics import median
    from time import perf_counter

    device = torch.device(training.device)
    warmup, active, repeats = _probe_options(options)
    original_rng = _probe_rng_state()
    durations, gpu_durations = [], []
    rows = sum(len(batch.steps) for batch in batches) * active
    peak_memory, optimizer_steps = 0, 0
    memory_budget = None
    try:
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            memory_budget = torch.cuda.mem_get_info(device)[0]
        for _ in range(repeats):
            _restore_probe_rng(original_rng)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
                allocated_before = torch.cuda.memory_allocated(device)
            probe = deepcopy(model)
            probe.network = probe.network.to(device).train()
            if hasattr(probe, "_execution_network"):
                del probe._execution_network
            optimizer = torch.optim.AdamW(
                probe.network.parameters(),
                lr=training.learning_rate,
                weight_decay=training.weight_decay,
            )
            started = None
            gpu_start = gpu_stop = None
            for step in range(warmup + active):
                if step == warmup:
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                        gpu_start = torch.cuda.Event(enable_timing=True)
                        gpu_stop = torch.cuda.Event(enable_timing=True)
                        gpu_start.record()
                    started = perf_counter()
                with torch.profiler.record_function("hft.probe.fit_batch"):
                    if source is not None:
                        with torch.profiler.record_function("hft.read"):
                            batches = _probe_source(source, training.batch_size)
                    result = probe.fit_batch(
                        batches,
                        optimizer=optimizer,
                        training=training,
                        collect_predictions=False,
                        epoch=0,
                    )
                if (
                    getattr(result.statistics, "skipped_updates", 0)
                    or any(
                        not torch.isfinite(parameter).all()
                        for parameter in probe.network.parameters()
                    )
                    or not isfinite(result.statistics.loss_total)
                ):
                    raise ValueError("nonfinite performance probe")
                if step >= warmup:
                    optimizer_steps += result.statistics.updates
                if profiler is not None:
                    profiler.step()
            if device.type == "cuda":
                gpu_stop.record()
                gpu_stop.synchronize()
                gpu_durations.append(gpu_start.elapsed_time(gpu_stop) / 1000)
                peak_memory = max(
                    peak_memory, torch.cuda.max_memory_allocated(device) - allocated_before
                )
            durations.append(perf_counter() - started)
            del optimizer, probe
        elapsed = median(durations)
        return {
            "batch_size": training.batch_size,
            "chunk_length": training.chunk_length,
            "status": "ok",
            "rows_per_second": rows / elapsed,
            "median_seconds": elapsed,
            "repeat_seconds": durations,
            "cuda_seconds": gpu_durations,
            "peak_memory_bytes": peak_memory,
            "available_memory_bytes": memory_budget,
            "optimizer_steps": optimizer_steps,
            "measured_groups": active * repeats,
            "memory_headroom_fraction": (
                1 - peak_memory / memory_budget if memory_budget else None
            ),
        }
    finally:
        _restore_probe_rng(original_rng)


def tune_training(model, data: Iterable[SequenceBatch], training: TrainingConfig) -> tuple:
    """Selects a measured fit_batch candidate without changing live model or RNG.

    Rejected candidates and effective settings are returned in a JSON-safe report.
    Unexpected model errors propagate; only OOM and numerical failures are rejected.
    """
    from dataclasses import replace

    options = dict(training.tuning)
    if not options.get("enabled", False):
        return training, {"enabled": False}
    if training.strategy == "ddp":
        raise ValueError(
            "DDP tuning requires isolated torchrun candidate launches; tune single first"
        )
    if getattr(training, "mode", "auto") == "resume" or (
        getattr(training, "mode", "auto") == "auto" and getattr(model, "_resume_payload", None)
    ):
        return training, {"enabled": True, "status": "preserved_resume_configuration"}
    sizes = options.get("batch_sizes", [1, 2, 4, 8, 16, 32, 64])
    for size in sizes:
        _integer(size, "batch_sizes", 1)
    chunk = training.chunk_length
    original_rng = _probe_rng_state()
    candidates = []
    try:
        sampled = _probe_source(data, max(sizes))
        for size in sizes:
            candidate = replace(training, batch_size=size, chunk_length=chunk)
            if size > len(sampled):
                candidates.append(
                    {"batch_size": size, "chunk_length": chunk, "status": "insufficient_data"}
                )
                continue
            try:
                report = _measure_training_candidate(
                    model, sampled[:size], candidate, options, source=data
                )
                if report["memory_headroom_fraction"] is not None and (
                    report["memory_headroom_fraction"] < 1 - options["memory_fraction"]
                ):
                    report["status"] = "memory_headroom"
            except (RuntimeError, ValueError) as error:
                message = str(error).lower()
                if isinstance(error, torch.OutOfMemoryError) or "out of memory" in message:
                    status = "oom"
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                elif any(
                    word in message for word in ("nonfinite", "non-finite", "nan loss", "infinite")
                ):
                    status = "nonfinite"
                else:
                    raise
                report = {"batch_size": size, "chunk_length": chunk, "status": status}
            candidates.append(report)
        eligible = [candidate for candidate in candidates if candidate["status"] == "ok"]
        if not eligible:
            error = ValueError("no safe training tuning candidate")
            error.report = {"enabled": True, "candidates": candidates}
            raise error
        fastest = max(candidate["rows_per_second"] for candidate in eligible)
        tied = [
            candidate for candidate in eligible if candidate["rows_per_second"] >= fastest * 0.97
        ]
        chosen = min(
            tied, key=lambda candidate: (candidate["batch_size"], candidate["chunk_length"])
        )
        effective = replace(
            training, batch_size=chosen["batch_size"], chunk_length=chosen["chunk_length"]
        )
        safe = [candidate for candidate in candidates if candidate["status"] == "ok"]
        recommendation = max(safe, key=lambda candidate: candidate["rows_per_second"])
        return effective, {
            "enabled": True,
            "candidates": candidates,
            "selected": {name: chosen[name] for name in ("batch_size", "chunk_length")},
            "recommendation": {
                name: recommendation[name] for name in ("batch_size", "chunk_length")
            },
        }
    finally:
        _restore_probe_rng(original_rng)


def profile_training(model, data: Iterable[SequenceBatch], training: TrainingConfig) -> dict:
    """Profiles bounded real training windows on a disposable model snapshot."""
    import platform

    options = dict(training.profiling)
    if not options.get("enabled", False):
        return {"enabled": False}
    if training.strategy != "single":
        raise ValueError("isolated profiling currently requires single-device strategy")
    warmup, active, repeats = _probe_options(options)
    original_rng = _probe_rng_state()
    activities = [torch.profiler.ProfilerActivity.CPU]
    if torch.device(training.device).type == "cuda":
        activities.append(torch.profiler.ProfilerActivity.CUDA)
    trace_dir = options.get("trace_dir")
    if trace_dir:
        Path(trace_dir).mkdir(parents=True, exist_ok=True)
    trace_number = 0

    def save_trace(profiler):
        nonlocal trace_number
        if trace_dir:
            trace_number += 1
            path = Path(trace_dir) / f"training-{trace_number:03}.json"
            if path.exists():
                raise FileExistsError(f"profiling trace already exists: {path}")
            profiler.export_chrome_trace(str(path))

    try:
        with torch.profiler.profile(
            activities=activities,
            schedule=torch.profiler.schedule(wait=0, warmup=warmup, active=active, repeat=repeats),
            on_trace_ready=save_trace,
            record_shapes=True,
            profile_memory=True,
        ) as profiler:
            with torch.profiler.record_function("hft.probe.read"):
                sampled = _probe_source(data, training.batch_size)
            report = _measure_training_candidate(
                model, sampled, training, options, profiler=profiler, source=data
            )
        report.update(
            {
                "enabled": True,
                "device": training.device,
                "versions": {
                    "python": platform.python_version(),
                    "torch": str(torch.__version__),
                    "numpy": np.__version__,
                    "cuda": torch.version.cuda,
                    "cudnn": torch.backends.cudnn.version(),
                },
                "device_name": (
                    torch.cuda.get_device_name(torch.device(training.device))
                    if torch.device(training.device).type == "cuda"
                    else platform.processor()
                ),
                "trace_files": trace_number,
                "overlap": (
                    "inspect exported CUDA trace; CPU duration alone does not establish overlap"
                ),
            }
        )
        return report
    finally:
        _restore_probe_rng(original_rng)


def measure_distributed_candidate(model, data, training: TrainingConfig) -> dict:
    """Measures one disposable torchrun trial; failures terminate this trial's process group.

    Call only in an isolated worker process. The orchestration layer launches a
    new process group for every candidate, so an OOM cannot poison a later trial.
    """
    from statistics import median

    runtime = DistributedRuntime.from_config(training)
    warmup, active, repeats = _probe_options(training.tuning)
    original_rng = capture_rng_state()
    original_weights = deepcopy(model.network.state_dict())
    durations, memories, steps = [], [], 0
    free_memory = (
        torch.cuda.mem_get_info(runtime.device)[0] if runtime.device.type == "cuda" else None
    )
    activities = [torch.profiler.ProfilerActivity.CPU]
    if runtime.device.type == "cuda":
        activities.append(torch.profiler.ProfilerActivity.CUDA)
    trace_dir = training.profiling.get("trace_dir")
    profiler = None
    try:
        model.network.to(runtime.device)
        wrapped = runtime.wrap_network(model.network)
        model._execution_network = wrapped
        if training.profiling["enabled"]:
            profiler = torch.profiler.profile(activities=activities, record_shapes=True)
            profiler.__enter__()
        batches = _probe_source(data, training.batch_size)
        if len(batches) != training.batch_size:
            raise ValueError("insufficient_data for distributed candidate")
        total_rows = sum(len(batch.steps) for batch in batches) * active
        for _ in range(repeats):
            model.network.load_state_dict(original_weights)
            restore_rng_state(original_rng)
            model.network.train()
            optimizer = ScheduledAdamW(model.network.parameters(), training)
            if runtime.device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(runtime.device)
            started = None
            for index in range(warmup + active):
                if index == warmup:
                    if runtime.device.type == "cuda":
                        torch.cuda.synchronize(runtime.device)
                    runtime.barrier()
                    started = perf_counter()
                with torch.profiler.record_function("hft.read"):
                    group = _probe_source(data, training.batch_size)
                local, dummy = runtime.local_group(group)
                if hasattr(wrapped, "is_dummy"):
                    wrapped.is_dummy = dummy
                result = model.fit_batch(
                    local,
                    optimizer=optimizer,
                    training=training,
                    collect_predictions=False,
                    epoch=0,
                )
                if not runtime.all_true(result.statistics.skipped_updates == 0):
                    raise ValueError("nonfinite distributed performance probe")
                if index >= warmup:
                    steps += result.statistics.updates
                if profiler is not None:
                    profiler.step()
            if runtime.device.type == "cuda":
                torch.cuda.synchronize(runtime.device)
            elapsed = perf_counter() - started
            durations.append(max(runtime.gather_objects(elapsed)))
            memories.append(
                torch.cuda.max_memory_allocated(runtime.device)
                if runtime.device.type == "cuda"
                else 0
            )
        memory = max(memories)
        headroom = 1 - memory / free_memory if free_memory else None
        headrooms = [value for value in runtime.gather_objects(headroom) if value is not None]
        report = dict(
            batch_size=training.batch_size,
            chunk_length=training.chunk_length,
            world_size=runtime.world_size,
            rows_per_second=total_rows / median(durations),
            repeat_seconds=durations,
            optimizer_steps=steps,
            peak_memory_bytes=max(runtime.gather_objects(memory)),
            memory_headroom_fraction=min(headrooms) if headrooms else None,
            status="ok",
        )
        return report
    finally:
        if profiler is not None:
            profiler.__exit__(None, None, None)
            if trace_dir:
                Path(trace_dir).mkdir(parents=True, exist_ok=True)
                profiler.export_chrome_trace(str(Path(trace_dir) / f"rank-{runtime.rank}.json"))
        model.__dict__.pop("_execution_network", None)
        runtime.close()


# Legacy AK epoch-checkpoint payload validation and restoration.
def _normalize_legacy_resume_payload(payload: Mapping, updates: int) -> dict:
    """Adapts validated AK AdamW/RNG snapshots to the current training loop."""
    old_rng = payload["rng"]
    numpy_state = old_rng["numpy"]
    optimizer = deepcopy(payload["optimizer"])
    optimizer["schedule_updates"] = updates
    return {
        "optimizer": optimizer,
        "rng": {
            "python": old_rng["python"],
            "numpy": (
                numpy_state["algorithm"],
                numpy_state["keys"],
                numpy_state["position"],
                numpy_state["has_gauss"],
                numpy_state["cached_gaussian"],
            ),
            "torch": old_rng["torch"],
            "cuda": old_rng["cuda"],
        },
    }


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
