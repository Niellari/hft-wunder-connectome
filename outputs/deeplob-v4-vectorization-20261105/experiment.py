"""Throwaway v4 feature-vectorization experiment; never mutates hft source."""

import argparse
import gc
import hashlib
import importlib.util
import json
import os
import shutil
from pathlib import Path
from statistics import median
from time import perf_counter, process_time

import numpy as np
import pyarrow as pa
import torch
from omegaconf import OmegaConf

from hft.data import SequenceDataset
from hft.models import load_model
from hft.models.deeplob import DeepLOBPredictor, _CausalFeatureBranch
from hft.models.training import TrainingConfig, _clip_grad_norm_float64_, fit_recurrent_batch
from hft.submission.export import export_deeplob
from hft.utils import FEATURE_COLUMNS, DataPoint

ROOT = Path(__file__).resolve().parent


class VectorizedBranch(_CausalFeatureBranch):
    """Causal lag gathering and stable, inclusive parallel EMA scan."""

    def features(self, features, state):
        with torch.no_grad():
            batch, length, _ = features.shape
            history_end = 16 * self.source_count
            history = state[:, 0, 0, :history_end].reshape(batch, 16, self.source_count)
            average = state[:, 0, 0, history_end:-16]
            valid = state[:, 0, 0, -16:]
            values = features.index_select(-1, self.source_indices)
            context = torch.cat((history.flip(1), values), dim=1)
            flags = torch.cat((valid.flip(1), valid.new_ones(batch, length)), dim=1)
            positions = torch.arange(length, device=values.device) + 16
            change = (values - context[:, 15 : 15 + length]) * flags[:, 15 : 15 + length, None]
            lag_positions = positions[:, None] - (self.delta_lags[None] + 1)
            difference = (
                values.index_select(-1, self.delta_indices)
                - context[:, lag_positions, self.delta_indices[None]]
            ) * flags[:, lag_positions]
            beta = 1 - self.alpha
            averages = self.alpha * change.index_select(-1, self.ema_indices)
            offset = 1
            while offset < length:
                averages = torch.cat(
                    (
                        averages[:, :offset],
                        averages[:, offset:] + beta.pow(offset) * averages[:, :-offset],
                    ),
                    dim=1,
                )
                offset *= 2
            powers = beta[None, :].pow(torch.arange(1, length + 1, device=values.device)[:, None])
            averages = averages + powers[None] * average[:, None]
            result = torch.cat((averages, difference), dim=-1).index_select(-1, self.output_indices)
            next_history = context[:, -16:].flip(1).reshape(batch, -1)
            next_valid = flags[:, -16:].flip(1)
            next_state = torch.cat((next_history, averages[:, -1], next_valid), dim=1)
            return result, next_state[:, None, None]


class HybridBranch(VectorizedBranch):
    """Keep the original one-event path, vectorize longer chunks."""

    def features(self, features, state):
        if features.shape[1] == 1:
            return _CausalFeatureBranch.features(self, features, state)
        return super().features(features, state)


def configuration():
    cfg = OmegaConf.load(ROOT / "config.yaml")
    torch.set_num_threads(cfg.threads)
    torch.set_num_interop_threads(1)
    pa.set_cpu_count(cfg.arrow_threads)
    pa.set_io_thread_count(1)
    return cfg


def write(name, value):
    path = ROOT / name
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False))
    temporary.replace(path)


def model_for(cfg, variant):
    model = load_model(Path(cfg.project_root) / cfg.artifact)
    if variant != "original":
        cls = VectorizedBranch if variant == "vectorized" else HybridBranch
        old = model.network.extra_branch
        branch = cls(old.names, old.mlp[0].out_features, old.mlp[2].out_features)
        branch.load_state_dict(old.state_dict())
        model.network.extra_branch = branch
    return model


def small_data(cfg):
    dataset = SequenceDataset(Path(cfg.project_root) / cfg.data).sample(
        cfg.inference_batches, cfg.seed
    )
    return list(dataset)


def error(actual, expected):
    return float((actual.detach() - expected.detach()).abs().max())


def verify(cfg):
    """Check real-data features, chunk boundaries, causality and network gradients."""
    # Arrange
    batches = small_data(cfg)
    original = model_for(cfg, "original").network.eval()
    vectorized = model_for(cfg, "vectorized").network.eval()
    hybrid = model_for(cfg, "hybrid").network.eval()
    maximum = dict(features=0.0, state=0.0, prediction=0.0, gradient=0.0)

    # Act / Assert: all five full real batches, including the 32-event tails.
    for batch in batches:
        left = original.extra_branch.initial_state(1)
        right = vectorized.extra_branch.initial_state(1)
        for start in range(0, len(batch.steps), cfg.chunk_length):
            x = torch.from_numpy(batch.features[start : start + cfg.chunk_length])[None]
            expected, left = original.extra_branch.features(x, left)
            actual, right = vectorized.extra_branch.features(x, right)
            torch.testing.assert_close(
                actual, expected, rtol=cfg.feature_rtol, atol=cfg.feature_atol
            )
            torch.testing.assert_close(right, left, rtol=cfg.feature_rtol, atol=cfg.feature_atol)
            maximum["features"] = max(maximum["features"], error(actual, expected))
            maximum["state"] = max(maximum["state"], error(right, left))

    # Act: compare network outputs, all state tensors and all trainable gradients.
    states = [network.initial_state(2) for network in (original, vectorized)]
    for start in (0, 256, 512):
        x = torch.from_numpy(np.stack([b.features[start : start + 256] for b in batches[:2]]))
        outputs = []
        for index, network in enumerate((original, vectorized)):
            network.zero_grad(set_to_none=True)
            value, states[index] = network(x, states[index])
            value.square().mean().backward()
            outputs.append(value.detach())
            states[index] = network.detach_state(states[index])

        # Assert
        torch.testing.assert_close(
            outputs[1], outputs[0], rtol=cfg.prediction_rtol, atol=cfg.prediction_atol
        )
        maximum["prediction"] = max(maximum["prediction"], error(outputs[1], outputs[0]))
        for a, b in zip(states[1], states[0], strict=True):
            torch.testing.assert_close(a, b, rtol=cfg.prediction_rtol, atol=cfg.prediction_atol)
        for a, b in zip(vectorized.parameters(), original.parameters(), strict=True):
            if a.grad is not None:
                torch.testing.assert_close(a.grad, b.grad, rtol=0.001, atol=0.00001)
                maximum["gradient"] = max(maximum["gradient"], error(a.grad, b.grad))

    # Arrange: irregular short chunks and a changed future.
    raw = torch.from_numpy(batches[0].features[:131])[None]
    branch = vectorized.extra_branch
    # Act
    expected, expected_state = branch.features(raw, branch.initial_state(1))
    state = branch.initial_state(1)
    pieces = []
    for piece in raw.split([1, 3, 7, 16, 100, 4], dim=1):
        value, state = branch.features(piece, state)
        pieces.append(value)
    altered = raw.clone()
    altered[:, 20:] += 17
    changed, _ = branch.features(altered, branch.initial_state(1))
    # Assert
    torch.testing.assert_close(
        torch.cat(pieces, 1), expected, rtol=cfg.feature_rtol, atol=cfg.feature_atol
    )
    torch.testing.assert_close(state, expected_state, rtol=cfg.feature_rtol, atol=cfg.feature_atol)
    torch.testing.assert_close(changed[:, :20], expected[:, :20], rtol=0, atol=0)
    assert torch.count_nonzero(expected[:, 0]) == 0
    # Act / Assert: hybrid must be bit-identical to the baseline for streaming.
    predictors = [DeepLOBPredictor(network) for network in (original, hybrid)]
    for row in batches[0].features[:512]:
        a, b = [predictor.predict_step(row) for predictor in predictors]
        np.testing.assert_array_equal(a, b)
    result = dict(
        passed=True, real_batch_ids=[b.seq_ix for b in batches], events=100000, max_errors=maximum
    )
    write("verification.json", result)
    print("VERIFIED", json.dumps(result), flush=True)


def export_variants(cfg):
    for name in ("original", "vectorized", "hybrid"):
        directory = ROOT / name
        directory.mkdir(exist_ok=True)
        model = model_for(cfg, name)
        export_deeplob(model, directory / "model.onnx")
        shutil.copyfile(
            Path(cfg.project_root) / "src/hft/submission/runtime.py", directory / "solution.py"
        )
        metadata = dict(
            format_version=4,
            kind="deeplob",
            input_size=112,
            feature_columns=FEATURE_COLUMNS,
            states=[
                dict(
                    input=f"state_{i}",
                    output=f"next_state_{i}",
                    shape=list(s.shape),
                    dtype="float32",
                )
                for i, s in enumerate(model.network.initial_state(1))
            ],
        )
        (directory / "deployment.json").write_text(json.dumps(metadata))
    digests = {
        name: hashlib.sha256((ROOT / name / "model.onnx").read_bytes()).hexdigest()
        for name in ("original", "vectorized", "hybrid")
    }
    write("exports.json", digests)
    print("EXPORTED", json.dumps(digests), flush=True)


def callback(name):
    spec = importlib.util.spec_from_file_location(
        "vector_bench_" + name, ROOT / name / "solution.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.PredictionModel()


def inference(cfg, runtime):
    """Paired, alternating sequential runs; includes resets and callback validation."""
    os.sched_setaffinity(0, {cfg.inference_cpu})
    torch.set_num_threads(cfg.inference_threads)
    batches = small_data(cfg)
    if runtime == "pytorch":
        batches = batches[: cfg.pytorch_inference_batches]
    names = ["original", "vectorized", "hybrid"]
    callbacks = {
        name: callback(name) if runtime == "onnx" else model_for(cfg, name).create_predictor()
        for name in names
    }
    times = {name: [] for name in names}
    cpu_times = {name: [] for name in names}
    max_errors = {name: 0.0 for name in names}
    max_state_errors = {name: 0.0 for name in names}
    events = sum(len(b.steps) for b in batches)
    per_batch_times = []
    for repeat in range(cfg.repeats):
        predictions = {name: np.zeros((len(batches), 20000, 2), np.float32) for name in names}
        totals = {name: 0.0 for name in names}
        cpu_totals = {name: 0.0 for name in names}
        for name in names:
            worker = callbacks[name]
            for step, row in enumerate(batches[0].features[: cfg.warmup_events]):
                if runtime == "onnx":
                    worker.predict(DataPoint(-999, step, step >= 99, row))
                else:
                    worker.predict_step(row)
        for index, batch in enumerate(batches):
            # Rotate all three variants through all positions, instead of always
            # putting one candidate in the middle of long measurement windows.
            rotation = (repeat + index) % len(names)
            order = names[rotation:] + names[:rotation]
            measured = {}
            cpu_measured = {}
            state_snapshots = {}
            for name in order:
                worker = callbacks[name]
                if runtime == "pytorch":
                    worker.reset()
                started = perf_counter()
                cpu_started = process_time()
                for step, row in enumerate(batch.features):
                    if runtime == "onnx":
                        value = worker.predict(DataPoint(batch.seq_ix, step, step >= 99, row))
                        if value is not None:
                            predictions[name][index, step] = value
                    else:
                        predictions[name][index, step] = worker.predict_step(row)
                seconds = perf_counter() - started
                cpu_seconds = process_time() - cpu_started
                totals[name] += seconds
                cpu_totals[name] += cpu_seconds
                measured[name] = seconds
                cpu_measured[name] = cpu_seconds
                if runtime == "onnx":
                    state_snapshots[name] = [value.copy() for value in worker.states]
            if runtime == "onnx":
                for name in names[1:]:
                    for actual, expected in zip(
                        state_snapshots[name], state_snapshots["original"], strict=True
                    ):
                        np.testing.assert_allclose(
                            actual, expected, rtol=cfg.prediction_rtol, atol=cfg.prediction_atol
                        )
                        max_state_errors[name] = max(
                            max_state_errors[name], float(np.max(np.abs(actual - expected)))
                        )
            per_batch_times.append(
                dict(repeat=repeat, seq_ix=batch.seq_ix, seconds=measured, cpu_seconds=cpu_measured)
            )
            print("INFERENCE", runtime, repeat, batch.seq_ix, json.dumps(measured), flush=True)
        for name in names:
            times[name].append(totals[name])
            cpu_times[name].append(cpu_totals[name])
        for name in names[1:]:
            a, b = predictions[name][:, 99:], predictions["original"][:, 99:]
            np.testing.assert_allclose(a, b, rtol=cfg.prediction_rtol, atol=cfg.prediction_atol)
            max_errors[name] = max(max_errors[name], float(np.max(np.abs(a - b))))
        write(runtime + "-partial.json", dict(times=times, max_errors=max_errors))
    result = dict(
        runtime=runtime,
        events_per_pass=events,
        repeats=cfg.repeats,
        real_batch_ids=[b.seq_ix for b in batches],
        seconds=times,
        medians={name: median(values) for name, values in times.items()},
        max_prediction_errors=max_errors,
        max_final_state_errors=max_state_errors,
        cpu_seconds=cpu_times,
        cpu_affinity=list(os.sched_getaffinity(0)),
        per_batch_times=per_batch_times,
    )
    write(runtime + ".json", result)


def synchronize(device):
    if device == "cuda":
        torch.cuda.synchronize()


def chunked_inference(cfg):
    """Compare the project's CPU batch-prediction path used by local validation."""
    os.sched_setaffinity(0, {cfg.inference_cpu})
    torch.set_num_threads(cfg.inference_threads)
    batches = small_data(cfg)
    names = ["original", "vectorized", "hybrid"]
    models = {name: model_for(cfg, name) for name in names}
    times = {name: [] for name in names}
    maximum = {name: 0.0 for name in names}
    for repeat in range(cfg.repeats):
        predictions = {}
        order = names[repeat:] + names[:repeat]
        for name in order:
            # Whole real batch warm-up; excluded from measured passes.
            list(
                models[name]._predict_recurrent(batches[:1], chunk_length=cfg.offline_chunk_length)
            )
            started = perf_counter()
            outputs = list(
                models[name]._predict_recurrent(batches, chunk_length=cfg.offline_chunk_length)
            )
            seconds = perf_counter() - started
            predictions[name] = np.stack([output.predictions for output in outputs])
            times[name].append(seconds)
            print("CHUNKED", repeat, name, seconds, flush=True)
        for name in names[1:]:
            a, b = predictions[name], predictions["original"]
            np.testing.assert_allclose(a, b, rtol=cfg.prediction_rtol, atol=cfg.prediction_atol)
            maximum[name] = max(maximum[name], float(np.max(np.abs(a - b))))
    write(
        "chunked.json",
        dict(
            events_per_pass=sum(len(b.steps) for b in batches),
            repeats=cfg.repeats,
            chunk_length=cfg.offline_chunk_length,
            seconds=times,
            medians={n: median(t) for n, t in times.items()},
            max_prediction_errors=maximum,
            cpu_affinity=list(os.sched_getaffinity(0)),
        ),
    )


def verify_cuda_training(cfg, batches):
    """Compare CUDA predictions, state, gradients, clipping and AdamW updates."""
    # Arrange
    networks = [model_for(cfg, name).network.cuda().train() for name in ("original", "vectorized")]
    optimizers = [
        torch.optim.AdamW(net.parameters(), lr=cfg.learning_rate, weight_decay=0)
        for net in networks
    ]
    states = [net.initial_state(len(batches)) for net in networks]
    maximum = dict(prediction=0.0, gradient=0.0, parameter=0.0, loss=0.0)
    # Act / Assert
    for start in (0, 256, 512):
        x = torch.from_numpy(np.stack([b.features[start : start + 256] for b in batches])).cuda()
        y = torch.from_numpy(np.stack([b.targets[start : start + 256] for b in batches])).cuda()
        selected = torch.from_numpy(
            np.stack([b.need_prediction[start : start + 256] for b in batches])
        ).cuda()
        outputs, losses = [], []
        for i, net in enumerate(networks):
            optimizers[i].zero_grad(set_to_none=True)
            output, states[i] = net(x, states[i])
            loss = (output[selected] - y[selected]).square().mean()
            loss.backward()
            outputs.append(output.detach())
            losses.append(loss.detach())
        torch.testing.assert_close(
            outputs[1], outputs[0], rtol=cfg.prediction_rtol, atol=cfg.prediction_atol
        )
        maximum["prediction"] = max(maximum["prediction"], error(outputs[1], outputs[0]))
        maximum["loss"] = max(maximum["loss"], error(losses[1], losses[0]))
        for a, b in zip(states[1], states[0], strict=True):
            torch.testing.assert_close(a, b, rtol=cfg.prediction_rtol, atol=cfg.prediction_atol)
        for a, b in zip(networks[1].parameters(), networks[0].parameters(), strict=True):
            if a.grad is not None:
                torch.testing.assert_close(a.grad, b.grad, rtol=0.001, atol=0.00001)
                maximum["gradient"] = max(maximum["gradient"], error(a.grad, b.grad))
        for i, net in enumerate(networks):
            _clip_grad_norm_float64_(net.parameters(), cfg.gradient_clip)
            optimizers[i].step()
            states[i] = net.detach_state(states[i])
        for a, b in zip(networks[1].parameters(), networks[0].parameters(), strict=True):
            torch.testing.assert_close(a, b, rtol=0.001, atol=0.00001)
            maximum["parameter"] = max(maximum["parameter"], error(a, b))
    write(
        "cuda-verification.json",
        dict(passed=True, max_errors=maximum, chunks=3, group_size=len(batches)),
    )
    print("CUDA VERIFIED", json.dumps(maximum), flush=True)


def training(cfg):
    """Compare unchanged fit_recurrent_batch with only the branch substituted."""
    full_dir = Path(cfg.project_root) / cfg.full_run
    process = json.loads((full_dir / "process.json").read_text())
    log = (full_dir / "train.log").read_text()
    if Path(f"/proc/{process['pid']}").exists() and "epoch=1/1 seq=10607 |" not in log:
        raise RuntimeError("Full GPU training is still running; no concurrent GPU benchmark")
    device = "cuda"
    torch.set_num_threads(cfg.training_threads)
    torch.backends.cuda.matmul.allow_tf32 = cfg.allow_tf32
    torch.backends.cudnn.allow_tf32 = cfg.allow_tf32
    torch.backends.cudnn.benchmark = cfg.cudnn_benchmark
    torch.backends.cudnn.deterministic = cfg.cudnn_deterministic
    dataset = SequenceDataset(Path(cfg.project_root) / cfg.data).sample(
        cfg.training_groups * cfg.training_group_size, cfg.seed
    )
    ids = list(dataset.sequence_ids)
    verify_cuda_training(cfg, tuple(dataset.select(ids[: cfg.training_group_size])))
    gc.collect()
    torch.cuda.empty_cache()
    training_cfg = TrainingConfig(
        batch_size=cfg.training_group_size,
        chunk_length=cfg.chunk_length,
        device=device,
        learning_rate=cfg.learning_rate,
        gradient_clip=cfg.gradient_clip,
        log_every_sequences=0,
    )
    times = {name: [] for name in ("original", "vectorized", "hybrid")}
    memory = {name: [] for name in times}
    losses = {name: [] for name in times}
    prediction_max = {name: 0.0 for name in ("vectorized", "hybrid")}
    for repeat in range(cfg.repeats):
        models = {name: model_for(cfg, name).network.to(device).train() for name in times}
        optimizers = {
            name: torch.optim.AdamW(net.parameters(), lr=cfg.learning_rate, weight_decay=0)
            for name, net in models.items()
        }
        # Warm up kernels and allocator; reset BOTH weights and optimizer afterward.
        warm_batches = tuple(dataset.select(ids[: cfg.training_group_size]))
        for name in times:
            fit_recurrent_batch(
                models[name],
                warm_batches,
                optimizer=optimizers[name],
                training=training_cfg,
                collect_predictions=True,
            )
            models[name].load_state_dict(model_for(cfg, "original").network.state_dict())
            optimizers[name] = torch.optim.AdamW(
                models[name].parameters(), lr=cfg.learning_rate, weight_decay=0
            )
        del warm_batches
        totals = {name: 0.0 for name in times}
        totals_loss = {name: 0.0 for name in times}
        peaks = {name: 0 for name in times}
        for group in range(cfg.training_groups):
            batches = tuple(
                dataset.select(
                    ids[group * cfg.training_group_size : (group + 1) * cfg.training_group_size]
                )
            )
            names = list(times)
            rotation = (repeat + group) % len(names)
            order = names[rotation:] + names[:rotation]
            results = {}
            for name in order:
                gc.collect()
                synchronize(device)
                torch.cuda.reset_peak_memory_stats()
                started = perf_counter()
                result = fit_recurrent_batch(
                    models[name],
                    batches,
                    optimizer=optimizers[name],
                    training=training_cfg,
                    collect_predictions=True,
                )
                synchronize(device)
                seconds = perf_counter() - started
                totals[name] += seconds
                totals_loss[name] += result.statistics.loss_total / result.statistics.elements
                peaks[name] = max(peaks[name], torch.cuda.max_memory_allocated())
                results[name] = result
                print("TRAIN", repeat, group, name, seconds, flush=True)
            a = np.stack(results["original"].predictions)
            for name in ("vectorized", "hybrid"):
                b = np.stack(results[name].predictions)
                prediction_max[name] = max(prediction_max[name], float(np.max(np.abs(a - b))))
            # Trajectories may diverge after hundreds of AdamW steps; record rather than hide it.
            del batches, results, a, b
        for name in times:
            times[name].append(totals[name])
            losses[name].append(totals_loss[name] / cfg.training_groups)
            memory[name].append(peaks[name] / 1024**2)
        write(
            "training-partial.json", dict(seconds=times, losses=losses, peak_allocated_mib=memory)
        )
        del models, optimizers
        gc.collect()
        torch.cuda.empty_cache()
    result = dict(
        device=device,
        torch=torch.__version__,
        gpu=torch.cuda.get_device_name(),
        real_batch_ids=ids,
        events_per_pass=len(ids) * 20000,
        repeats=cfg.repeats,
        groups=cfg.training_groups,
        group_size=cfg.training_group_size,
        chunk=cfg.chunk_length,
        seconds=times,
        medians={name: median(values) for name, values in times.items()},
        group_mean_losses=losses,
        max_prediction_trajectory_difference=prediction_max,
        peak_allocated_mib=memory,
        concurrent_full_run_status=json.loads((full_dir / "status.json").read_text()),
        concurrent_cpu_validation=Path(f"/proc/{process['pid']}").exists(),
    )
    write("training.json", result)


def original_control(cfg):
    """Measure original-vs-original drift under the same CUDA training recipe."""
    torch.set_num_threads(cfg.training_threads)
    torch.backends.cuda.matmul.allow_tf32 = cfg.allow_tf32
    torch.backends.cudnn.allow_tf32 = cfg.allow_tf32
    torch.backends.cudnn.benchmark = cfg.cudnn_benchmark
    torch.backends.cudnn.deterministic = cfg.cudnn_deterministic
    dataset = SequenceDataset(Path(cfg.project_root) / cfg.data).sample(
        cfg.training_groups * cfg.training_group_size, cfg.seed
    )
    ids = list(dataset.sequence_ids)
    networks = [model_for(cfg, "original").network.cuda().train() for _ in range(2)]
    optimizers = [
        torch.optim.AdamW(net.parameters(), lr=cfg.learning_rate, weight_decay=0)
        for net in networks
    ]
    recipe = TrainingConfig(
        batch_size=cfg.training_group_size,
        chunk_length=cfg.chunk_length,
        device="cuda",
        learning_rate=cfg.learning_rate,
        gradient_clip=cfg.gradient_clip,
        log_every_sequences=0,
    )
    maximum = 0.0
    groups = []
    for group in range(cfg.training_groups):
        batches = tuple(
            dataset.select(
                ids[group * cfg.training_group_size : (group + 1) * cfg.training_group_size]
            )
        )
        cpu_rng = torch.get_rng_state()
        cuda_rng = torch.cuda.get_rng_state()
        results = []
        for index, net in enumerate(networks):
            torch.set_rng_state(cpu_rng)
            torch.cuda.set_rng_state(cuda_rng)
            results.append(
                fit_recurrent_batch(
                    net,
                    batches,
                    optimizer=optimizers[index],
                    training=recipe,
                    collect_predictions=True,
                )
            )
        a, b = [np.stack(result.predictions) for result in results]
        difference = float(np.max(np.abs(a - b)))
        maximum = max(maximum, difference)
        groups.append(
            dict(
                group=group,
                max_prediction_difference=difference,
                mean_loss=[r.statistics.loss_total / r.statistics.elements for r in results],
            )
        )
        print("ORIGINAL CONTROL", json.dumps(groups[-1]), flush=True)
    write(
        "original-control.json",
        dict(
            max_prediction_difference=maximum,
            groups=groups,
            identical_initial_weights=True,
            matched_rng_before_each_group=True,
            cudnn_deterministic=cfg.cudnn_deterministic,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "phase", choices=["verify", "export", "onnx", "pytorch", "chunked", "training", "control"]
    )
    args = parser.parse_args()
    config = configuration()
    if args.phase == "verify":
        verify(config)
    elif args.phase == "export":
        export_variants(config)
    elif args.phase in ("onnx", "pytorch"):
        inference(config, args.phase)
    elif args.phase == "chunked":
        chunked_inference(config)
    elif args.phase == "control":
        original_control(config)
    else:
        training(config)
