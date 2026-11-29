"""Full-data, three-seed GRU training hypotheses; isolated research runner."""

# ruff: noqa: E402 -- select the frozen research snapshot before importing hft.

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
from copy import deepcopy
from dataclasses import asdict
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
from hft.models import GRUModel, load_model
from hft.models import gru as gru_module
from hft.models import training as training_module
from hft.models.base import PredictionBatch
from hft.models.progress import TrainingStatistics
from hft.models.training import (
    AffineCalibrationStats,
    BatchTrainingResult,
    TrainingConfig,
    _clip_grad_norm_float64_,
    iter_training_groups,
)

ORIGINAL_PREDICT = GRUModel.predict
ORIGINAL_FIT_GROUP = gru_module.fit_recurrent_batch
CONTEXT = None


def write_json(path: Path, value) -> None:
    """Atomically publish a local result or progress record."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False))
    temporary.replace(path)


def parameter_hash(model) -> str:
    """Fingerprint ordered parameters independently of serialization metadata."""
    digest = hashlib.sha256()
    for name, value in model.network.state_dict().items():
        digest.update(name.encode())
        digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def setup(cfg) -> None:
    """Configure the existing CUDA environment without installing packages."""
    torch.set_num_threads(cfg.runtime.torch_threads)
    torch.set_num_interop_threads(1)
    pa.set_cpu_count(cfg.runtime.arrow_cpu_threads)
    pa.set_io_thread_count(cfg.runtime.arrow_io_threads)
    torch.backends.cuda.matmul.allow_tf32 = cfg.runtime.allow_tf32
    torch.backends.cudnn.allow_tf32 = cfg.runtime.allow_tf32


def predict_grouped(model, data):
    """Evaluate independent state streams together, preserving source row order."""
    cfg = OmegaConf.load(OUT / "config.yaml")
    if not model.fitted:
        raise ValueError("model must be fitted")
    device = next(model.network.parameters()).device
    network = deepcopy(model.network).to(device).eval()
    for batches in iter_training_groups(data, cfg.runtime.prediction_group_batches):
        for batch in batches:
            model.validate_batch(batch)
        x = torch.from_numpy(np.stack([b.features for b in batches])).to(device)
        state = network.initial_state(len(batches))
        predictions = torch.empty((len(batches), 20000, 2), device=device)
        with torch.inference_mode():
            for start in range(0, 20000, cfg.runtime.prediction_chunk_length):
                stop = min(start + cfg.runtime.prediction_chunk_length, 20000)
                output, state = network(x[:, start:stop], state)
                predictions[:, start:stop] = output
        values = predictions.cpu().numpy()
        if not np.isfinite(values).all():
            raise ValueError("nonfinite validation prediction")
        for batch, prediction in zip(batches, values, strict=True):
            yield PredictionBatch(batch, prediction.copy())


def weighted_piece(prediction, target, weights, denominator):
    """Contribution to a window-normalized two-target weighted MSE."""
    errors = (prediction - target).square()
    return ((weights * errors).sum(0) / denominator.clamp_min(1e-8)).mean()


class Experiment:
    """Research settings and epoch-based stopping alongside the shared fit loop."""

    def __init__(self, cfg, variant, seed, path, train_batches):
        self.cfg, self.variant, self.seed, self.path = cfg, variant, seed, path
        self.arm = cfg.variants[variant]
        self.train_batches = train_batches
        self.steps_per_epoch = math.ceil(train_batches / cfg.training.batch_size) * math.ceil(
            20000 / self.arm.update_span
        )
        self.steps = 0
        self.epoch_step = 0
        self.current_epoch = 0
        self.batches_in_epoch = 0
        self.group_seconds = []
        self.epoch_started = 0.0
        self.best_significant = -math.inf
        self.bad_epochs = 0
        self.records = []
        self.stop_reason = None
        if (path / "epochs.json").exists():
            previous = json.loads((path / "epochs.json").read_text())
            self.records = previous["epochs"]
            self.best_significant = previous["best_significant"]
            self.bad_epochs = previous["bad_epochs"]

    def learning_rate(self, epoch, epoch_step):
        schedules = self.cfg.schedules
        if self.arm.schedule == "step":
            return float(schedules.initial_lr if epoch == 1 else schedules.step_lr)
        progress = (epoch - 1 + epoch_step / self.steps_per_epoch) / schedules.cosine_epochs
        progress = min(max(progress, 0), 1)
        return float(
            schedules.cosine_min_lr
            + (schedules.initial_lr - schedules.cosine_min_lr)
            * (1 + math.cos(math.pi * progress))
            / 2
        )

    def status(self, phase, **values):
        write_json(
            OUT / "status.json",
            dict(
                state="running",
                variant=self.variant,
                seed=self.seed,
                phase=phase,
                epoch=self.current_epoch,
                train_batches=self.batches_in_epoch,
                total_train_batches=self.train_batches,
                finished_runs=len(list(OUT.glob("*/seed-*/result.json"))),
                total_runs=len(self.cfg.variants) * len(self.cfg.seeds),
                pid=os.getpid(),
                **values,
            ),
        )

    def epoch_end(self, model, epoch, report):
        assert self.batches_in_epoch == self.train_batches
        assert self.epoch_step == self.steps_per_epoch
        assert model.history[-1].optimizer_steps == self.steps
        score = report["weighted_pearson"]
        if score > self.best_significant + self.cfg.selection.minimum_improvement:
            self.best_significant, self.bad_epochs = score, 0
        else:
            self.bad_epochs += 1
        record = dict(
            epoch=epoch,
            discovery_wp=score,
            best_epoch=model.selected_epoch,
            cumulative_optimizer_steps=self.steps,
            epoch_optimizer_steps=self.epoch_step,
            epoch_wall_seconds=perf_counter() - self.epoch_started,
            validation_seconds=report["elapsed_seconds"],
            group_compute_seconds=sum(self.group_seconds),
            lr_last=self.learning_rate(epoch, self.steps_per_epoch - 1),
            peak_cuda_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
        )
        self.records.append(record)
        stopping = (
            epoch >= self.cfg.selection.minimum_epochs
            and self.bad_epochs >= self.cfg.selection.patience
        )
        if stopping:
            self.stop_reason = "discovery_plateau"
        elif epoch == self.cfg.selection.maximum_epochs:
            self.stop_reason = "maximum_epochs_reached"
        write_json(
            self.path / "epochs.json",
            dict(
                epochs=self.records,
                best_significant=self.best_significant,
                bad_epochs=self.bad_epochs,
                stop_reason=self.stop_reason,
            ),
        )
        self.status("epoch_finished", discovery_wp=score, best_epoch=model.selected_epoch)
        print(json.dumps(dict(event="epoch_finished", **record)), flush=True)
        return stopping


def fit_group(network, batches, *, optimizer, training, collect_predictions=True, epoch=0):
    """Train a group with explicit BPTT chunks and controlled optimizer windows."""
    context = CONTEXT
    if epoch != context.current_epoch:
        context.current_epoch = epoch
        context.epoch_step = context.batches_in_epoch = 0
        context.group_seconds = []
        context.epoch_started = perf_counter()
        torch.cuda.reset_peak_memory_stats()
    started = perf_counter()
    device = next(network.parameters()).device
    x = torch.from_numpy(np.stack([b.features for b in batches])).to(device)
    raw_target = torch.from_numpy(np.stack([b.targets for b in batches])).to(device)
    weights = raw_target.clamp(-2, 2).abs()
    target = raw_target.clamp(-2, 2) if context.arm.clipped_target else raw_target
    hidden = network.initial_state(len(batches))
    predictions = (
        torch.empty((len(batches), 20000, 2), device=device) if collect_predictions else None
    )
    deferred = []
    span = int(context.arm.update_span)
    for start in range(0, 20000, span):
        stop = min(start + span, 20000)
        selected_start = max(start, 99)
        denominator = weights[:, selected_start:stop].reshape(-1, 2).sum(0)
        optimizer.zero_grad(set_to_none=True)
        loss_total = torch.zeros((), device=device)
        mse_total = torch.zeros((), device=device)
        for position in range(start, stop, training.chunk_length):
            end = min(position + training.chunk_length, stop)
            output, hidden = network(x[:, position:end], hidden)
            if predictions is not None:
                predictions[:, position:end].copy_(output.detach())
            offset = max(99 - position, 0)
            if offset < end - position:
                y = target[:, position + offset : end].reshape(-1, 2)
                prediction = output[:, offset:].reshape(-1, 2)
                w = weights[:, position + offset : end].reshape(-1, 2)
                loss = weighted_piece(prediction, y, w, denominator)
                loss.backward()
                loss_total += loss.detach()
                raw_y = raw_target[:, position + offset : end].reshape(-1, 2)
                mse_total += (prediction.detach() - raw_y).square().sum()
            hidden = network.detach_state(hidden)
        if not torch.isfinite(loss_total):
            raise ValueError("nonfinite weighted training loss")
        gradient_norm = _clip_grad_norm_float64_(network.parameters(), training.gradient_clip)
        lr = context.learning_rate(epoch, context.epoch_step)
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.step()
        context.steps += 1
        context.epoch_step += 1
        elements = (stop - selected_start) * len(batches) * 2
        deferred.append((mse_total / elements, gradient_norm, elements))
    stats = TrainingStatistics()
    losses = torch.stack([v[0] for v in deferred]).cpu().tolist()
    norms = torch.stack([v[1] for v in deferred]).cpu().tolist()
    for mse, norm, item in zip(losses, norms, deferred, strict=True):
        stats.add_step(mse, item[2], norm, training.gradient_clip)
    values = None
    if predictions is not None:
        values = tuple(v.copy() for v in predictions.cpu().numpy())
    context.batches_in_epoch += len(batches)
    context.group_seconds.append(perf_counter() - started)
    if context.batches_in_epoch % 512 == 0 or context.batches_in_epoch == context.train_batches:
        context.status(
            "selection_validation"
            if context.batches_in_epoch == context.train_batches
            else "training",
            optimizer_steps=context.steps,
            lr=lr,
            elapsed_epoch_seconds=perf_counter() - context.epoch_started,
        )
    return BatchTrainingResult(values, stats)


def evaluate_selected(model, valid, reference, context):
    """Fit discovery calibration after selection; verification only observes results."""
    model.network.to("cuda")
    started = perf_counter()
    context.status("calibration_discovery")
    statistics = AffineCalibrationStats()
    for output in model.predict(valid.select(reference["protocol"]["discovery"])):
        batch = output.sequence
        statistics.add(batch.targets, output.predictions, batch.need_prediction & batch.is_scored)
    calibration = statistics.fit()
    context.status("verification")
    comparison = CalibrationComparison()
    predictions, targets, ids = [], [], []
    for output in model.predict(valid.select(reference["protocol"]["verification"])):
        batch = output.sequence
        comparison.add(batch, output.predictions, calibration)
        mask = batch.need_prediction & batch.is_scored
        predictions.append(output.predictions[mask])
        targets.append(batch.targets[mask])
        ids.append(np.full(int(mask.sum()), batch.seq_ix, np.int64))
    np.savez(
        context.path / "verification-predictions.npz",
        predictions=np.concatenate(predictions),
        targets=np.concatenate(targets),
        seq_ix=np.concatenate(ids),
    )
    return dict(
        **comparison.result(), calibration=calibration, evaluation_seconds=perf_counter() - started
    )


def worker(cfg, variant, seed):
    """Run one seed/variant, saving resumable epoch checkpoints and best weights."""
    global CONTEXT
    setup(cfg)
    path = OUT / variant / f"seed-{seed}"
    path.mkdir(parents=True, exist_ok=True)
    root = Path(cfg.project_root)
    train = SequenceDataset(root / cfg.data.train)
    valid = SequenceDataset(root / cfg.data.valid, mask_path=root / cfg.data.valid_mask)
    reference = json.loads((root / cfg.reference_report).read_text())
    discovery = valid.select(reference["protocol"]["discovery"])
    assert len(train.sequence_ids) == 10607 and len(discovery.sequence_ids) == 936
    assert not set(train.sequence_ids) & set(valid.sequence_ids)
    assert not set(discovery.sequence_ids) & set(reference["protocol"]["verification"])
    CONTEXT = Experiment(cfg, variant, seed, path, len(train.sequence_ids))
    training_module._experiment_epoch_end = CONTEXT.epoch_end
    gru_module.fit_recurrent_batch = fit_group
    GRUModel.predict = predict_grouped
    if (path / "artifact").exists() and (path / "training-result.json").exists():
        model = load_model(path / "artifact")
        result = json.loads((path / "training-result.json").read_text())
        CONTEXT.current_epoch = result["completed_epochs"]
        result.update(evaluate_selected(model, valid, reference, CONTEXT))
        write_json(path / "result.json", result)
        return
    model = GRUModel(**OmegaConf.to_container(cfg.model))
    model.reset_parameters(seed)
    initial_hash = parameter_hash(model)
    config = OmegaConf.to_container(cfg.training)
    config.update(seed=seed, chunk_length=CONTEXT.arm.chunk_length)
    checkpoints = sorted(
        path.glob("checkpoints*/batch-*"), key=lambda item: int(item.name.split("-")[-1])
    )
    checkpoint_root = path / "checkpoints"
    if checkpoints:
        model = load_model(checkpoints[-1])
        CONTEXT.steps = model._resume_state.optimizer_steps
        if len(CONTEXT.records) < len(model.history):
            for saved in model.history[len(CONTEXT.records) :]:
                entry = asdict(saved) if hasattr(saved, "epoch") else saved
                CONTEXT.records.append(
                    dict(
                        epoch=entry["epoch"],
                        discovery_wp=entry["validation"]["weighted_pearson"],
                        best_epoch=None,
                        cumulative_optimizer_steps=entry["optimizer_steps"],
                        recovered_from_checkpoint=True,
                    )
                )
            CONTEXT.best_significant, CONTEXT.bad_epochs = -math.inf, 0
            for record in CONTEXT.records:
                if (
                    record["discovery_wp"]
                    > CONTEXT.best_significant + cfg.selection.minimum_improvement
                ):
                    CONTEXT.best_significant, CONTEXT.bad_epochs = record["discovery_wp"], 0
                else:
                    CONTEXT.bad_epochs += 1
        checkpoint_root = path / f"checkpoints-resumed-{CONTEXT.steps}"
    model.resolved_config["hypothesis_experiment"] = dict(
        variant=variant,
        seed=seed,
        settings=OmegaConf.to_container(CONTEXT.arm),
        selection=OmegaConf.to_container(cfg.selection),
        initial_weights_sha256=initial_hash,
    )
    CONTEXT.status("initializing")
    started = perf_counter()
    model.fit(
        train,
        val_data=discovery,
        training=TrainingConfig(**config),
        checkpoint_dir=checkpoint_root,
    )
    fit_seconds = perf_counter() - started
    model.save(path / "artifact")
    result = dict(
        variant=variant,
        seed=seed,
        initial_weights_sha256=initial_hash,
        best_epoch=model.selected_epoch,
        best_discovery_wp=max(r["discovery_wp"] for r in CONTEXT.records),
        completed_epochs=len(model.history),
        fit_seconds=fit_seconds,
        train_batches_per_epoch=len(train.sequence_ids),
        optimizer_steps_per_epoch=CONTEXT.steps_per_epoch,
        total_optimizer_steps=CONTEXT.steps,
        stop_reason=CONTEXT.stop_reason,
        epochs=CONTEXT.records,
    )
    write_json(path / "training-result.json", result)
    result.update(evaluate_selected(model, valid, reference, CONTEXT))
    write_json(path / "result.json", result)
    print(json.dumps(dict(event="run_finished", **result)), flush=True)


def queue(cfg):
    """Run all requested full-data arms sequentially on the single GPU."""
    outcomes = []
    for seed in cfg.seeds:
        for variant in cfg.variants:
            path = OUT / variant / f"seed-{seed}"
            path.mkdir(parents=True, exist_ok=True)
            if not (path / "result.json").exists():
                command = [
                    sys.executable,
                    "-u",
                    str(OUT / "run.py"),
                    "--worker",
                    variant,
                    str(seed),
                ]
                with (path / "run.log").open("a") as log:
                    subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
            outcomes.append(json.loads((path / "result.json").read_text()))
            write_json(OUT / "results.json", dict(runs=outcomes))
    subprocess.run([sys.executable, str(OUT / "analyze.py")], check=True)
    write_json(OUT / "status.json", dict(state="completed", runs=len(outcomes)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", nargs=2, metavar=("VARIANT", "SEED"))
    args = parser.parse_args()
    cfg = OmegaConf.load(OUT / "config.yaml")
    if args.worker:
        worker(cfg, args.worker[0], int(args.worker[1]))
    else:
        queue(cfg)


if __name__ == "__main__":
    try:
        main()
    except BaseException as error:
        status_path = OUT / "status.json"
        previous = json.loads(status_path.read_text()) if status_path.exists() else {}
        previous.update(state="failed", pid=os.getpid(), error=repr(error))
        write_json(status_path, previous)
        raise
