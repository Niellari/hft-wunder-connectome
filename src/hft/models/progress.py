"""Bounded-memory diagnostics from the forward passes used for training."""

import json
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from math import isfinite
from time import perf_counter

import numpy as np
from loguru import logger

from hft.utils import GlobalAccumulator

from .training import TrainingConfig, _integer

_MOMENTS = ("weight", "mean_y", "mean_p", "m2_y", "m2_p", "cross")
_COUNTERS = ("blocks_seen", "selected_rows", "nonempty_blocks")
_DIAGNOSTICS = ("attempts", "skipped_updates", "state_resets", "dropped_events")
_EVENT_LIMIT = 1000


@dataclass
class TrainingStatistics:
    """Accumulate loss, gradient diagnostics and Weighted Pearson during training."""

    metric: GlobalAccumulator = field(default_factory=GlobalAccumulator)
    loss_total: float = 0.0
    mse_total: float = 0.0
    elements: int = 0
    grad_norm_max: float = 0.0
    updates: int = 0
    clipped_updates: int = 0
    attempts: int = 0
    skipped_updates: int = 0
    skip_reasons: dict[str, int] = field(default_factory=dict)
    state_resets: int = 0
    events: list[dict] = field(default_factory=list)
    dropped_events: int = 0

    def to_state(self) -> dict:
        """Serializes loss counters and global weighted moments."""
        return dict(
            loss_total=self.loss_total,
            mse_total=self.mse_total,
            elements=self.elements,
            grad_norm_max=self.grad_norm_max,
            updates=self.updates,
            clipped_updates=int(self.clipped_updates),
            attempts=self.attempts,
            skipped_updates=self.skipped_updates,
            skip_reasons=dict(self.skip_reasons),
            state_resets=self.state_resets,
            events=deepcopy(self.events),
            dropped_events=self.dropped_events,
            metric={
                **{n: getattr(self.metric, n).tolist() for n in _MOMENTS},
                **{n: getattr(self.metric, n) for n in _COUNTERS},
            },
        )

    @classmethod
    def from_state(cls, payload: Mapping) -> "TrainingStatistics":
        """Restores finite, consistently shaped statistics without recomputing metrics."""
        try:
            legacy_fields = {
                "loss_total",
                "elements",
                "grad_norm_max",
                "updates",
                "clipped_updates",
                "metric",
            }
            extra_fields = set(_DIAGNOSTICS) | {"skip_reasons", "events"}
            valid_fields = (legacy_fields, legacy_fields | extra_fields)
            if set(payload) not in (
                *valid_fields,
                *(fields | {"mse_total"} for fields in valid_fields),
            ):
                raise ValueError("invalid statistics fields")
            result = cls()
            for name in ("loss_total", "grad_norm_max"):
                value = payload[name]
                if (
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not isfinite(value)
                    or value < 0
                ):
                    raise ValueError(f"invalid statistics {name}")
                setattr(result, name, value)
            result.mse_total = payload.get("mse_total", result.loss_total)
            if (
                not isinstance(result.mse_total, (int, float))
                or not isfinite(result.mse_total)
                or result.mse_total < 0
            ):
                raise ValueError("invalid statistics mse_total")
            for name in ("elements", "updates", "clipped_updates"):
                setattr(result, name, _integer(payload[name], name))
            if result.clipped_updates > result.updates or bool(result.elements) != bool(
                result.updates
            ):
                raise ValueError("inconsistent statistics counters")
            if set(payload) in (legacy_fields, legacy_fields | {"mse_total"}):
                result.attempts = result.updates
            else:
                for name in _DIAGNOSTICS:
                    setattr(result, name, _integer(payload[name], name))
                reasons = payload["skip_reasons"]
                if not isinstance(reasons, Mapping) or any(
                    not isinstance(name, str) or not name for name in reasons
                ):
                    raise ValueError("invalid skip reasons")
                result.skip_reasons = {
                    name: _integer(count, "skip reason count", 1) for name, count in reasons.items()
                }
                if (
                    result.attempts != result.updates + result.skipped_updates
                    or sum(result.skip_reasons.values()) != result.skipped_updates
                    or result.state_resets > result.skipped_updates
                ):
                    raise ValueError("inconsistent statistics skip counters")
                events = payload["events"]
                if (
                    not isinstance(events, list)
                    or len(events) > _EVENT_LIMIT
                    or any(not isinstance(event, dict) for event in events)
                ):
                    raise ValueError("invalid statistics events")
                json.dumps(events, allow_nan=False)
                result.events = deepcopy(events)
            metric = payload["metric"]
            if set(metric) != set(_MOMENTS + _COUNTERS):
                raise ValueError("invalid metric state fields")
            for name in _MOMENTS:
                array = np.asarray(metric[name], dtype=np.float64)
                if array.shape != (2,) or not np.isfinite(array).all():
                    raise ValueError("invalid metric moments")
                if name in {"weight", "m2_y", "m2_p"} and (array < 0).any():
                    raise ValueError("negative metric weights or variance")
                setattr(result.metric, name, array.copy())
            for name in _COUNTERS:
                setattr(result.metric, name, _integer(metric[name], name))
            if (
                result.metric.nonempty_blocks > result.metric.blocks_seen
                or result.metric.selected_rows > result.metric.blocks_seen * 19901
            ):
                raise ValueError("inconsistent metric counters")
            return result
        except (KeyError, TypeError, OverflowError) as error:
            raise ValueError("invalid statistics state") from error

    def add_step(
        self,
        loss: float,
        elements: int,
        gradient_norm: float,
        max_norm: float,
        *,
        mse: float | None = None,
    ):
        self.loss_total += loss * elements
        self.mse_total += (loss if mse is None else mse) * elements
        self.elements += elements
        self.grad_norm_max = max(self.grad_norm_max, gradient_norm)
        self.updates += 1
        self.attempts += 1
        # Match the scaling coefficient in _clip_grad_norm_float64_, including its epsilon.
        self.clipped_updates += gradient_norm + 1e-6 > max_norm

    def add_event(self, event: Mapping) -> None:
        """Retains the latest diagnostic details without discarding exact counters."""
        if not isinstance(event, Mapping):
            raise ValueError("invalid statistics event")
        record = deepcopy(dict(event))
        json.dumps(record, allow_nan=False)
        self.events.append(record)
        overflow = max(0, len(self.events) - _EVENT_LIMIT)
        if overflow:
            del self.events[:overflow]
            self.dropped_events += overflow

    def add_skip(
        self, reason: str, event: Mapping | None = None, *, state_reset: bool = False
    ) -> None:
        """Records one skipped original chunk and its recurrent-state decision."""
        if not isinstance(reason, str) or not reason or type(state_reset) is not bool:
            raise ValueError("invalid statistics skip")
        if event is not None:
            self.add_event(event)
        self.attempts += 1
        self.skipped_updates += 1
        self.skip_reasons[reason] = self.skip_reasons.get(reason, 0) + 1
        self.state_resets += int(state_reset)

    def merge(self, source: "TrainingStatistics") -> None:
        """Merges update diagnostics; batch predictions supply metric observations."""
        self.loss_total += source.loss_total
        self.mse_total += source.mse_total
        self.elements += source.elements
        self.grad_norm_max = max(self.grad_norm_max, source.grad_norm_max)
        for name in ("updates", "clipped_updates", *_DIAGNOSTICS):
            setattr(self, name, getattr(self, name) + getattr(source, name))
        for reason, count in source.skip_reasons.items():
            self.skip_reasons[reason] = self.skip_reasons.get(reason, 0) + count
        for event in source.events:
            self.add_event(event)

    def format(self, *, prefix: str = "") -> str:
        metric = self.metric.result() if self.metric.selected_rows else None
        loss = f"{self.loss_total / self.elements:.6g}" if self.elements else "null"
        scores = {
            name: f"{metric[name]:.6f}" if metric is not None else "null"
            for name in ("t0", "t1", "weighted_pearson")
        }
        clipped = 100 * self.clipped_updates / self.updates if self.updates else 0.0
        return (
            f"{prefix}loss={loss} "
            f"{prefix}wp_t0={scores['t0']} "
            f"{prefix}wp_t1={scores['t1']} "
            f"{prefix}weighted_pearson={scores['weighted_pearson']} | "
            f"grad_norm_max={self.grad_norm_max:.6g} "
            f"clipped={clipped:.1f}% attempts={self.attempts} "
            f"skipped_updates={self.skipped_updates} state_resets={self.state_resets}"
        )


class TrainingProgress:
    def __init__(self, training: TrainingConfig, *, emit: bool = True):
        self.training = training
        self.emit = emit
        self.started = perf_counter()

    def to_state(self) -> dict:
        """Captures the epoch, partial logging window and active fit time."""
        return dict(
            epoch=self.epoch,
            sequences=self.sequences,
            elapsed_seconds=perf_counter() - self.started,
            total=self.total.to_state(),
            window=self.window.to_state(),
            next_log_batch=self.next_log_batch,
        )

    def restore_state(self, payload: Mapping) -> None:
        """Restores epoch statistics and excludes downtime from elapsed fit time."""
        try:
            if set(payload) != {
                "epoch",
                "sequences",
                "elapsed_seconds",
                "total",
                "window",
                "next_log_batch",
            }:
                raise ValueError("invalid progress state fields")
            epoch = _integer(payload["epoch"], "epoch", 1)
            sequences = _integer(payload["sequences"], "sequences")
            interval = self.training.log_every_sequences
            threshold = (sequences // interval + 1) * interval if interval else None
            if payload["next_log_batch"] != threshold:
                raise ValueError("progress window logging threshold is inconsistent")
            self.next_log_batch = threshold
            elapsed = payload["elapsed_seconds"]
            if (
                isinstance(elapsed, bool)
                or not isinstance(elapsed, (int, float))
                or not isfinite(elapsed)
                or elapsed < 0
            ):
                raise ValueError("invalid elapsed time")
            total = TrainingStatistics.from_state(payload["total"])
            window = TrainingStatistics.from_state(payload["window"])
            if (
                window.elements > total.elements
                or window.metric.blocks_seen > total.metric.blocks_seen
                or any(getattr(window, name) > getattr(total, name) for name in _DIAGNOSTICS)
            ):
                raise ValueError("progress window exceeds epoch totals")
            self.epoch, self.sequences, self.total, self.window = epoch, sequences, total, window
            self.started = perf_counter() - elapsed
        except (KeyError, TypeError, OverflowError) as error:
            raise ValueError("invalid progress state") from error

    def start_epoch(self, epoch: int):
        self.epoch = epoch
        self.sequences = 0
        self.next_log_batch = self.training.log_every_sequences or None
        self.window = TrainingStatistics()
        self.total = TrainingStatistics()

    def add_step(self, loss: float, elements: int, gradient_norm: float):
        for statistics in (self.window, self.total):
            statistics.add_step(loss, elements, gradient_norm, self.training.gradient_clip)

    def add_batch(self, batches, result) -> None:
        """Adds group update totals once and metrics separately for each batch."""
        source = result.statistics
        for statistics in (self.window, self.total):
            statistics.merge(source)
        masks = getattr(result, "prediction_masks", None)
        if masks is None:
            masks = (None for _ in batches)
        for batch, prediction, mask in zip(batches, result.predictions, masks, strict=True):
            self.add_sequence(batch, prediction, prediction_mask=mask, log=False)
        if self.next_log_batch is not None and self.sequences >= self.next_log_batch:
            self.finish_interval()

    def add_sequence(self, batch, predictions, *, prediction_mask=None, log=True):
        predictions = np.asarray(predictions, dtype=np.float32)
        if predictions.shape != batch.targets.shape:
            raise ValueError("invalid training prediction shape")
        finite_rows = np.isfinite(predictions).all(axis=1)
        mask = np.asarray(batch.need_prediction, dtype=bool) & finite_rows
        if prediction_mask is not None:
            prediction_mask = np.asarray(prediction_mask)
            if prediction_mask.dtype != np.bool_ or prediction_mask.shape != mask.shape:
                raise ValueError("invalid training prediction mask")
            mask &= prediction_mask
        # GlobalAccumulator also checks excluded predictions; replace only missing rows.
        safe_predictions = np.where(finite_rows[:, None], predictions, 0.0)
        for statistics in (self.window, self.total):
            statistics.metric.add(batch.targets, safe_predictions, mask)
        self.sequences += 1
        if log and self.next_log_batch is not None and self.sequences >= self.next_log_batch:
            self.finish_interval()

    def _write(self, message: str):
        if not self.emit:
            return
        seconds = int(perf_counter() - self.started)
        hours, remainder = divmod(seconds, 3600)
        minutes, seconds = divmod(remainder, 60)
        logger.opt(raw=True).info(
            f"epoch={self.epoch}/{self.training.epochs} seq={self.sequences} | "
            f"{message} | elapsed={hours:02d}:{minutes:02d}:{seconds:02d}\n"
        )

    def finish_interval(self):
        if self.window.elements or self.window.metric.blocks_seen or self.window.attempts:
            if self.emit:
                self._write(self.window.format())
            self.window = TrainingStatistics()
        interval = self.training.log_every_sequences
        self.next_log_batch = (self.sequences // interval + 1) * interval if interval else None

    def finish_epoch(self, validation: dict | None, selected_epoch: int):
        if not self.emit:
            return
        message = f"epoch_end | {self.total.format(prefix='train_')}"
        if validation is not None:
            message += (
                f" | valid_wp_t0={validation['t0']:.6f} "
                f"valid_wp_t1={validation['t1']:.6f} "
                f"valid_weighted_pearson={validation['weighted_pearson']:.6f}"
            )
        self._write(f"{message} | best_epoch={selected_epoch}")

    @staticmethod
    def validation(report: Mapping) -> None:
        """Logs validation even when ordinary train logging is disabled."""
        logger.opt(raw=True).info(
            f"validation scope={report['scope']} epoch={report['epoch']} "
            f"train_batches={report['train_batches_seen']} "
            f"wp_t0={report['t0']:.6f} wp_t1={report['t1']:.6f} "
            f"weighted_pearson={report['weighted_pearson']:.6f} "
            f"duration={report['duration_seconds']:.2f}s\n"
        )
