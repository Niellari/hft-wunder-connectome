"""Controlled, local GRU loss experiment; artifacts stay under this directory."""

# ruff: noqa: E402 -- select the frozen experiment snapshot before importing hft.

import argparse
import hashlib
import json
import math
import os
import platform
import resource
import sys
from pathlib import Path
from time import perf_counter

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT / "source_snapshot"))

import numpy as np
import pyarrow as pa
import torch
from omegaconf import OmegaConf

from hft.data import SequenceDataset
from hft.evaluation.evaluator import CalibrationComparison
from hft.models import GRUModel
from hft.models import training as training_module
from hft.models.training import AffineCalibrationStats, TrainingConfig


def write_json(path: Path, value: dict) -> None:
    """Atomically replace an experiment report."""
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False))
    temp.replace(path)


def network_hash(model: GRUModel) -> str:
    """Fingerprint ordered initial parameters for between-arm equality checks."""
    digest = hashlib.sha256()
    for key, tensor in model.network.state_dict().items():
        digest.update(key.encode())
        digest.update(tensor.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


class LossController:
    """Choose a fixed or scheduled objective without resetting AdamW."""

    def __init__(self, variant: str, cfg, train_batches: int):
        self.variant = variant
        self.mixed_weight = float(cfg.mixed_weight)
        total_groups = math.ceil(train_batches / cfg.training.batch_size)
        self.switch_batches = round(total_groups * cfg.switch_fraction) * cfg.training.batch_size
        self.batches_seen = 0
        self.updates = 0
        self.weighted_updates = 0
        self.clipped_updates = 0
        self.gradient_norm_max = 0.0
        self.group_seconds = []

    @property
    def alpha(self) -> float:
        if self.variant == "mse":
            return 0.0
        if self.variant == "weighted_mse":
            return 1.0
        if self.variant == "mixed_50":
            return self.mixed_weight
        if self.variant == "mse_then_weighted":
            return float(self.batches_seen >= self.switch_batches)
        raise ValueError(self.variant)

    def __call__(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        error = (prediction - target).square()
        if self.alpha == 0:
            return error.mean()
        weights = target.clamp(-2, 2).abs()
        weighted = ((weights * error).sum(0) / weights.sum(0).clamp_min(1e-8)).mean()
        if self.alpha == 1:
            return weighted
        return (1 - self.alpha) * error.mean() + self.alpha * weighted


def preflight(cfg) -> dict:
    """Check endpoint losses, gradients, schedule and seeded initialization."""
    # Arrange
    target = torch.tensor([[0.0, 5.0], [1.0, -1.0], [-3.0, 0.5]])
    prediction = torch.tensor([[0.2, 2.0], [0.5, 0.3], [-1.0, 0.7]])
    weights = target.clamp(-2, 2).abs()
    squared = (prediction - target).square()
    expected_mse = squared.mean()
    expected_weighted = ((squared * weights).sum(0) / weights.sum(0)).mean()
    values = {}

    # Act
    for name in cfg.variants:
        controller = LossController(name, cfg, 10607)
        probe = prediction.clone().requires_grad_()
        loss = controller(probe, target)
        loss.backward()
        values[name] = float(loss.detach())

        # Assert
        assert torch.isfinite(probe.grad).all()
        if name == "mse":
            torch.testing.assert_close(loss, expected_mse)
        elif name == "weighted_mse":
            torch.testing.assert_close(loss, expected_weighted)
        elif name == "mixed_50":
            torch.testing.assert_close(loss, 0.5 * (expected_mse + expected_weighted))
        else:
            torch.testing.assert_close(loss, expected_mse)
            assert controller.switch_batches == 5312
            controller.batches_seen = controller.switch_batches
            torch.testing.assert_close(controller(prediction, target), expected_weighted)
    a, b = GRUModel(), GRUModel()
    a.reset_parameters(cfg.training.seed)
    b.reset_parameters(cfg.training.seed)
    assert network_hash(a) == network_hash(b)
    return dict(status="passed", losses=values, initial_weights_sha256=network_hash(a))


def calibrate_and_measure(model, data, reference, path: Path, status: dict) -> dict:
    """Fit discovery-only coefficients and save row-aligned verification outputs."""
    started = perf_counter()
    model.network.to("cuda")
    stats = AffineCalibrationStats()
    status.update(phase="discovery", evaluated_batches=0)
    for index, output in enumerate(
        model.predict(data.select(reference["protocol"]["discovery"])), 1
    ):
        batch = output.sequence
        stats.add(batch.targets, output.predictions, batch.need_prediction & batch.is_scored)
        if index % 128 == 0:
            status.update(evaluated_batches=index)
            write_json(OUT / "status.json", status)
    coefficients = stats.fit()
    discovery_seconds = perf_counter() - started
    comparison = CalibrationComparison()
    predictions, targets, ids = [], [], []
    status.update(phase="verification", evaluated_batches=0)
    for index, output in enumerate(
        model.predict(data.select(reference["protocol"]["verification"])), 1
    ):
        batch = output.sequence
        comparison.add(batch, output.predictions, coefficients)
        mask = batch.need_prediction & batch.is_scored
        predictions.append(output.predictions[mask])
        targets.append(batch.targets[mask])
        ids.append(np.full(int(mask.sum()), batch.seq_ix, np.int64))
        if index % 128 == 0:
            status.update(evaluated_batches=index)
            write_json(OUT / "status.json", status)
    np.savez(
        path / "verification-predictions.npz",
        predictions=np.concatenate(predictions),
        targets=np.concatenate(targets),
        seq_ix=np.concatenate(ids),
    )
    return dict(
        **comparison.result(),
        calibration=coefficients,
        discovery_seconds=discovery_seconds,
        evaluation_seconds=perf_counter() - started,
        calibration_fit_batches=len(reference["protocol"]["discovery"]),
        verification_batches=len(reference["protocol"]["verification"]),
    )


def run_variant(name: str, cfg, train, valid, reference, initial_hash: str) -> dict:
    """Train one final checkpoint with the same initialization and data budget."""
    path = OUT / name
    if (path / "result.json").exists():
        return json.loads((path / "result.json").read_text())
    path.mkdir(exist_ok=True)
    model = GRUModel(**OmegaConf.to_container(cfg.model))
    model.reset_parameters(cfg.training.seed)
    assert network_hash(model) == initial_hash
    controller = LossController(name, cfg, len(train.sequence_ids))
    training_module._experiment_loss = controller
    original_fit_batch = model.fit_batch
    status = dict(state="running", variant=name, phase="training", pid=os.getpid())

    def tracked_fit_batch(batches, **kwargs):
        start = perf_counter()
        result = original_fit_batch(batches, **kwargs)
        controller.group_seconds.append(perf_counter() - start)
        controller.updates += result.statistics.updates
        controller.weighted_updates += int(controller.alpha == 1) * result.statistics.updates
        controller.clipped_updates += result.statistics.clipped_updates
        controller.gradient_norm_max = max(
            controller.gradient_norm_max, result.statistics.grad_norm_max
        )
        controller.batches_seen += len(batches)
        if controller.batches_seen % 512 == 0 or controller.batches_seen == len(train.sequence_ids):
            status.update(
                train_batches=controller.batches_seen,
                total_train_batches=len(train.sequence_ids),
                alpha=controller.alpha,
                elapsed_seconds=perf_counter() - started,
            )
            write_json(OUT / "status.json", status)
        return result

    model.fit_batch = tracked_fit_batch
    write_json(OUT / "status.json", status)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    started = perf_counter()
    model.fit(train, training=TrainingConfig(**OmegaConf.to_container(cfg.training)))
    torch.cuda.synchronize()
    seconds = perf_counter() - started
    peak_mib = torch.cuda.max_memory_allocated() / 2**20
    assert controller.batches_seen == len(train.sequence_ids)
    assert controller.updates == 26228
    if name == "mse_then_weighted":
        assert controller.weighted_updates == 13114
    model.resolved_config["experiment"] = dict(
        variant=name,
        mixed_weight=float(cfg.mixed_weight),
        switch_batches=controller.switch_batches,
        loss_targets="raw, unclipped",
        weights="abs(clip(target,-2,2)), normalized per target within each chunk",
        checkpoint_selection="final fixed-budget checkpoint; no validation selection",
        initial_weights_sha256=initial_hash,
    )
    if not (path / "artifact").exists():
        model.save(path / "artifact")
    result = dict(
        variant=name,
        initial_weights_sha256=initial_hash,
        train_batches=controller.batches_seen,
        optimizer_steps=controller.updates,
        weighted_steps=controller.weighted_updates,
        train_seconds=seconds,
        train_batches_per_second=controller.batches_seen / seconds,
        group_seconds_median=float(np.median(controller.group_seconds[1:])),
        peak_cuda_allocated_mib=peak_mib,
        clipped_update_fraction=controller.clipped_updates / controller.updates,
        gradient_norm_max=controller.gradient_norm_max,
    )
    write_json(path / "training-measurements.json", result)
    print(json.dumps(dict(event="training_finished", **result)), flush=True)
    result.update(calibrate_and_measure(model, valid, reference, path, status))
    write_json(path / "result.json", result)
    print(json.dumps(dict(event="variant_finished", **result)), flush=True)
    del model
    torch.cuda.empty_cache()
    return result


def main() -> None:
    """Run preflight or the four-arm comparison from a frozen local snapshot."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    cfg = OmegaConf.load(OUT / "config.yaml")
    torch.set_num_threads(cfg.runtime.torch_threads)
    torch.set_num_interop_threads(1)
    pa.set_cpu_count(cfg.runtime.arrow_cpu_threads)
    pa.set_io_thread_count(cfg.runtime.arrow_io_threads)
    torch.backends.cuda.matmul.allow_tf32 = cfg.runtime.allow_tf32
    torch.backends.cudnn.allow_tf32 = cfg.runtime.allow_tf32
    check = preflight(cfg)
    write_json(OUT / "preflight.json", check)
    if args.preflight:
        print(json.dumps(check))
        return
    root = Path(cfg.project_root)
    train = SequenceDataset(root / cfg.data.train)
    if args.smoke:
        # Arrange
        batches = list(SequenceDataset(root / cfg.data.train, max_sequences=2))
        smoke_training = OmegaConf.to_container(cfg.training)
        smoke_training.update(batch_size=2, log_every_sequences=0)
        for name in cfg.variants:
            controller = LossController(name, cfg, 10607)
            training_module._experiment_loss = controller
            model = GRUModel(**OmegaConf.to_container(cfg.model))
            model.reset_parameters(cfg.training.seed)
            before = network_hash(model)

            # Act
            model.fit(batches, training=TrainingConfig(**smoke_training))

            # Assert
            assert model.fitted and len(model.history) == 1
            assert network_hash(model) != before
            assert all(torch.isfinite(p).all() for p in model.network.parameters())
        write_json(OUT / "smoke.json", dict(status="passed", real_train_batches=2, variants=4))
        print("All four real-data training smoke checks passed", flush=True)
        return
    valid = SequenceDataset(root / cfg.data.valid, mask_path=root / cfg.data.mask)
    reference = json.loads((root / cfg.reference_report).read_text())
    assert len(train.sequence_ids) == 10607
    discovery = set(reference["protocol"]["discovery"])
    verification = set(reference["protocol"]["verification"])
    assert not discovery & verification
    assert discovery | verification == set(valid.sequence_ids)
    assert not set(train.sequence_ids) & (discovery | verification)
    write_json(
        OUT / "protocol.json",
        dict(
            config=OmegaConf.to_container(cfg, resolve=True),
            train=train.describe(),
            discovery_ids=sorted(discovery),
            verification_ids=sorted(verification),
            initial_weights_sha256=check["initial_weights_sha256"],
            torch=torch.__version__,
            python=platform.python_version(),
            device=torch.cuda.get_device_name(),
            limitations="one seed, one epoch; existing validation reused; exploratory comparison",
        ),
    )
    results = []
    for name in cfg.variants:
        results.append(
            run_variant(name, cfg, train, valid, reference, check["initial_weights_sha256"])
        )
        write_json(OUT / "results.json", dict(variants=results))
    write_json(
        OUT / "status.json",
        dict(
            state="completed",
            variants=len(results),
            peak_process_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        ),
    )


if __name__ == "__main__":
    try:
        main()
    except BaseException as error:
        write_json(OUT / "status.json", dict(state="failed", error=repr(error), pid=os.getpid()))
        raise
