"""Bounded-memory diagnostics from the forward passes used for training."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from math import isfinite
from time import perf_counter

import numpy as np
from loguru import logger

from hft.utils import GlobalAccumulator

from .training import TrainingConfig, _integer

_MOMENTS = ("weight", "mean_y", "mean_p", "m2_y", "m2_p", "cross")
_COUNTERS = ("blocks_seen", "selected_rows", "nonempty_blocks")


@dataclass
class TrainingStatistics:
    """Accumulate loss, gradient diagnostics and Weighted Pearson during training."""

    metric: GlobalAccumulator = field(default_factory=GlobalAccumulator)
    loss_total: float = 0.0
    elements: int = 0
    grad_norm_max: float = 0.0
    updates: int = 0
    clipped_updates: int = 0

    def to_state(self) -> dict:
        """Serializes loss counters and global weighted moments."""
        return dict(
            loss_total=self.loss_total,
            elements=self.elements,
            grad_norm_max=self.grad_norm_max,
            updates=self.updates,
            clipped_updates=int(self.clipped_updates),
            metric={
                **{n: getattr(self.metric, n).tolist() for n in _MOMENTS},
                **{n: getattr(self.metric, n) for n in _COUNTERS},
            },
        )

    @classmethod
    def from_state(cls, payload: Mapping) -> "TrainingStatistics":
        """Restores finite, consistently shaped statistics without recomputing metrics."""
        try:
            if set(payload) != {
                "loss_total",
                "elements",
                "grad_norm_max",
                "updates",
                "clipped_updates",
                "metric",
            }:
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
            for name in ("elements", "updates", "clipped_updates"):
                setattr(result, name, _integer(payload[name], name))
            if result.clipped_updates > result.updates or bool(result.elements) != bool(
                result.updates
            ):
                raise ValueError("inconsistent statistics counters")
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

    def add_step(self, loss: float, elements: int, gradient_norm: float, max_norm: float):
        self.loss_total += loss * elements
        self.elements += elements
        self.grad_norm_max = max(self.grad_norm_max, gradient_norm)
        self.updates += 1
        # Match the scaling coefficient in _clip_grad_norm_float64_, including its epsilon.
        self.clipped_updates += gradient_norm + 1e-6 > max_norm

    def format(self, *, prefix: str = "") -> str:
        metric = self.metric.result()
        return (
            f"{prefix}loss={self.loss_total / self.elements:.6g} "
            f"{prefix}wp_t0={metric['t0']:.6f} "
            f"{prefix}wp_t1={metric['t1']:.6f} "
            f"{prefix}weighted_pearson={metric['weighted_pearson']:.6f} | "
            f"grad_norm_max={self.grad_norm_max:.6g} "
            f"clipped={100 * self.clipped_updates / self.updates:.1f}%"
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
            statistics.loss_total += source.loss_total
            statistics.elements += source.elements
            statistics.updates += source.updates
            statistics.clipped_updates += source.clipped_updates
            statistics.grad_norm_max = max(statistics.grad_norm_max, source.grad_norm_max)
        for batch, prediction in zip(batches, result.predictions, strict=True):
            self.add_sequence(batch, prediction, log=False)
        if self.next_log_batch is not None and self.sequences >= self.next_log_batch:
            self.finish_interval()

    def add_sequence(self, batch, predictions, *, log=True):
        for statistics in (self.window, self.total):
            statistics.metric.add(batch.targets, predictions, batch.need_prediction)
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
        if self.window.elements:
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
