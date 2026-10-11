"""Bounded-memory diagnostics from the forward passes used for training."""

from dataclasses import dataclass, field
from time import perf_counter

from hft.utils import GlobalAccumulator

from .training import TrainingConfig


@dataclass
class TrainingStatistics:
    """Accumulate loss, gradient diagnostics and Weighted Pearson during training."""

    metric: GlobalAccumulator = field(default_factory=GlobalAccumulator)
    loss_total: float = 0.0
    elements: int = 0
    grad_norm_max: float = 0.0
    updates: int = 0
    clipped_updates: int = 0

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


class _TrainingProgress:
    def __init__(self, training: TrainingConfig):
        self.training = training
        self.started = perf_counter()

    def start_epoch(self, epoch: int):
        self.epoch = epoch
        self.sequences = 0
        self.window = TrainingStatistics()
        self.total = TrainingStatistics()

    def add_step(self, loss: float, elements: int, gradient_norm: float):
        for statistics in (self.window, self.total):
            statistics.add_step(loss, elements, gradient_norm, self.training.gradient_clip)

    def add_sequence(self, batch, predictions):
        for statistics in (self.window, self.total):
            statistics.metric.add(batch.targets, predictions, batch.need_prediction)
        self.sequences += 1
        if self.sequences % self.training.log_every_sequences == 0:
            self.finish_interval()

    def _write(self, message: str):
        seconds = int(perf_counter() - self.started)
        hours, remainder = divmod(seconds, 3600)
        minutes, seconds = divmod(remainder, 60)
        print(
            f"epoch={self.epoch}/{self.training.epochs} seq={self.sequences} | "
            f"{message} | elapsed={hours:02d}:{minutes:02d}:{seconds:02d}",
            flush=True,
        )

    def finish_interval(self):
        if self.window.elements:
            self._write(self.window.format())
            self.window = TrainingStatistics()

    def finish_epoch(self, validation: dict | None, selected_epoch: int):
        message = f"epoch_end | {self.total.format(prefix='train_')}"
        if validation is not None:
            message += (
                f" | valid_wp_t0={validation['t0']:.6f} "
                f"valid_wp_t1={validation['t1']:.6f} "
                f"valid_weighted_pearson={validation['weighted_pearson']:.6f}"
            )
        self._write(f"{message} | best_epoch={selected_epoch}")
