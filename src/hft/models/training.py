import hashlib
import json
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field, fields
from math import isfinite

import numpy as np

from hft.data.datasets import SequenceBatch, SequenceDataset
from hft.utils import SEQUENCE_LENGTH, TARGET_COLUMNS, WARMUP


@dataclass(frozen=True)
class TrainingConfig:
    epochs: int = 1
    chunk_length: int = 512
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
            "seed",
            "log_every_sequences",
            "validation_every_batches",
            "validation_sample_batches",
            "validation_sample_seed",
        ):
            value = getattr(self, name)
            if type(value) is not int or value < (
                1 if name in {"epochs", "chunk_length", "validation_sample_batches"} else 0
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
    format_version: int = 1
    continuation_mode: str = "fresh_optimizer"

    def __post_init__(self):
        from .progress import _TrainingProgress

        try:
            json.dumps(asdict(self), allow_nan=False)
            config = TrainingConfig.from_config(self.training_config)
            if type(self.format_version) is not int or self.format_version != 1:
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
            steps_per_batch = (
                (SEQUENCE_LENGTH - 1) // config.chunk_length - WARMUP // config.chunk_length + 1
            )
            if self.train_batches_seen != count or self.optimizer_steps != count * steps_per_batch:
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
            for epoch, record in enumerate(self.history, 1):
                if (
                    type(record["epoch"]) is not int
                    or record["epoch"] != epoch
                    or type(record["training_mse"]) not in (int, float)
                    or not isfinite(record["training_mse"])
                    or record["training_mse"] < 0
                ):
                    raise ValueError("invalid epoch history")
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
            progress = _TrainingProgress(config, emit=False)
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
            expected_window = (
                0
                if previous_epoch
                else (
                    expected_batches % config.log_every_sequences
                    if config.log_every_sequences
                    else expected_batches
                )
            )
            if progress.window.metric.blocks_seen != expected_window:
                raise ValueError("progress window does not match logging position")
            rows_per_batch = SEQUENCE_LENGTH - WARMUP
            for statistics in (progress.total, progress.window):
                batches = statistics.metric.blocks_seen
                if (
                    statistics.elements != batches * rows_per_batch * len(TARGET_COLUMNS)
                    or statistics.updates != batches * steps_per_batch
                    or statistics.metric.selected_rows != batches * rows_per_batch
                    or statistics.metric.nonempty_blocks != batches
                ):
                    raise ValueError("progress statistics do not match completed batches")
            if progress.window.clipped_updates > progress.total.clipped_updates:
                raise ValueError("window clipping statistics exceed epoch totals")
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
