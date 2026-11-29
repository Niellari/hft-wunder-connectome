"""Isolated torch.compile spike for the current hybrid DeepLOB feature chunk."""

import argparse
import gc
import hashlib
import json
import os
import signal
import subprocess
import sys
import traceback
from pathlib import Path
from statistics import median
from time import perf_counter, sleep

import numpy as np
import pyarrow as pa
import torch
from omegaconf import OmegaConf

from hft.data import SequenceDataset
from hft.models import TrainingConfig, load_model
from hft.models.training import _clip_grad_norm_float64_, fit_recurrent_batch

ROOT = Path(__file__).resolve().parent


def write(name, value):
    """Publish finite JSON atomically so the supervisor can inspect progress."""
    path = ROOT / name
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False))
    temporary.replace(path)


def setup():
    cfg = OmegaConf.load(ROOT / "config.yaml")
    torch.set_num_threads(cfg.threads)
    torch.set_num_interop_threads(1)
    pa.set_cpu_count(cfg.arrow_threads)
    pa.set_io_thread_count(1)
    torch.manual_seed(cfg.seed)
    torch.backends.cuda.matmul.allow_tf32 = cfg.allow_tf32
    torch.backends.cudnn.allow_tf32 = cfg.allow_tf32
    torch.backends.cudnn.benchmark = cfg.cudnn_benchmark
    torch.backends.cudnn.deterministic = cfg.cudnn_deterministic
    return cfg


def load(cfg):
    return load_model(Path(cfg.project_root) / cfg.artifact)


def selected(cfg):
    return SequenceDataset(Path(cfg.project_root) / cfg.data).sample(
        cfg.groups * cfg.group_size, cfg.seed
    )


def prefix(cfg, length):
    """Read real prefixes while retaining only one full Parquet batch at a time."""
    dataset = selected(cfg)
    pieces, targets, masks = [], [], []
    ids = list(dataset.sequence_ids[: cfg.group_size])
    for batch in dataset.select(ids):
        pieces.append(batch.features[:length].copy())
        targets.append(batch.targets[:length].copy())
        masks.append(batch.need_prediction[:length].copy())
    return np.stack(pieces), np.stack(targets), np.stack(masks), ids


def synchronize():
    torch.cuda.synchronize()


class CompiledChunk:
    """Compile only the measured shape; retain eager tails and owned graph outputs."""

    def __init__(self, branch, mode, cfg):
        os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(ROOT / "cache" / mode)
        os.environ["TRITON_CACHE_DIR"] = str(ROOT / "triton-cache" / mode)
        self.raw = branch._features_chunk
        self.mode = mode
        self.shape = (cfg.group_size, cfg.chunk_length, 112)
        self.compiled = torch.compile(self.raw, mode=mode, fullgraph=True, dynamic=False)
        self.calls = 0
        self.fallbacks = 0
        branch._features_chunk = self

    def __call__(self, values, state):
        if tuple(values.shape) != self.shape:
            self.fallbacks += 1
            return self.raw(values, state)
        self.calls += 1
        if self.mode == "reduce-overhead":
            torch.compiler.cudagraph_mark_step_begin()
        features, next_state = self.compiled(values, state)
        if self.mode == "reduce-overhead":
            # A later graph replay must not overwrite history or the MLP's saved
            # input. These copies stay outside the compiled graph and are timed.
            return features.clone(), next_state.clone()
        return features, next_state


def maximum_error(actual, expected):
    return float((actual.detach() - expected.detach()).abs().max())


def counter_snapshot():
    from torch._dynamo.utils import counters

    return {
        str(name): {str(k): int(v) for k, v in values.items() if isinstance(v, int)}
        for name, values in counters.items()
    }


def probe(cfg, mode):
    """Time cold compilation, then validate histories, gradients and eager tails."""
    raw, targets, masks, ids = prefix(cfg, 3 * cfg.chunk_length)
    baseline = load(cfg).network.cuda().train()
    candidate = load(cfg).network.cuda().train()
    adapter = CompiledChunk(candidate.extra_branch, mode, cfg)
    x = torch.from_numpy(raw[:, : cfg.chunk_length].copy()).cuda()
    state = candidate.extra_branch.initial_state(cfg.group_size)
    synchronize()
    write(f"{mode}-progress.json", dict(phase="first_compile", monotonic=perf_counter()))
    start = perf_counter()
    actual, next_state = candidate.extra_branch.features(x, state)
    synchronize()
    first_seconds = perf_counter() - start
    write(f"{mode}-progress.json", dict(phase="correctness", first_call_seconds=first_seconds))
    expected, expected_state = baseline.extra_branch.features(x, state)
    torch.testing.assert_close(actual, expected, rtol=cfg.feature_rtol, atol=cfg.feature_atol)
    torch.testing.assert_close(
        next_state, expected_state, rtol=cfg.feature_rtol, atol=cfg.feature_atol
    )
    errors = dict(
        features=maximum_error(actual, expected),
        state=maximum_error(next_state, expected_state),
        prediction=0.0,
        gradient=0.0,
        parameter=0.0,
        loss=0.0,
    )
    print("FIRST CALL", mode, first_seconds, flush=True)

    # Check that an output remains valid after later replays. Warm capture too.
    saved = actual.clone()
    warm_start = perf_counter()
    for _ in range(3):
        _, next_state = candidate.extra_branch.features(x, next_state)
    synchronize()
    warm_seconds = perf_counter() - warm_start
    torch.testing.assert_close(actual, saved, rtol=0, atol=0)
    del actual, expected, next_state, expected_state, saved

    optimizers = [
        torch.optim.AdamW(net.parameters(), lr=cfg.learning_rate, weight_decay=0)
        for net in (baseline, candidate)
    ]
    hidden = [net.initial_state(cfg.group_size) for net in (baseline, candidate)]
    for start in range(0, 3 * cfg.chunk_length, cfg.chunk_length):
        x = torch.from_numpy(raw[:, start : start + cfg.chunk_length].copy()).cuda()
        y = torch.from_numpy(targets[:, start : start + cfg.chunk_length].copy()).cuda()
        selected_rows = torch.from_numpy(masks[:, start : start + cfg.chunk_length].copy()).cuda()
        outputs, losses = [], []
        for i, net in enumerate((baseline, candidate)):
            optimizers[i].zero_grad(set_to_none=True)
            output, hidden[i] = net(x, hidden[i])
            loss = (output[selected_rows] - y[selected_rows]).square().mean()
            loss.backward()
            outputs.append(output.detach())
            losses.append(loss.detach())
        torch.testing.assert_close(
            outputs[1], outputs[0], rtol=cfg.prediction_rtol, atol=cfg.prediction_atol
        )
        errors["prediction"] = max(errors["prediction"], maximum_error(outputs[1], outputs[0]))
        errors["loss"] = max(errors["loss"], maximum_error(losses[1], losses[0]))
        for a, b in zip(hidden[1], hidden[0], strict=True):
            torch.testing.assert_close(a, b, rtol=cfg.prediction_rtol, atol=cfg.prediction_atol)
        for a, b in zip(candidate.parameters(), baseline.parameters(), strict=True):
            if a.grad is not None:
                torch.testing.assert_close(
                    a.grad, b.grad, rtol=cfg.gradient_rtol, atol=cfg.gradient_atol
                )
                errors["gradient"] = max(errors["gradient"], maximum_error(a.grad, b.grad))
        for i, net in enumerate((baseline, candidate)):
            _clip_grad_norm_float64_(net.parameters(), cfg.gradient_clip)
            optimizers[i].step()
            hidden[i] = net.detach_state(hidden[i])
        for a, b in zip(candidate.parameters(), baseline.parameters(), strict=True):
            torch.testing.assert_close(a, b, rtol=cfg.gradient_rtol, atol=cfg.gradient_atol)
            errors["parameter"] = max(errors["parameter"], maximum_error(a, b))

    # Shape tails are explicitly eager; streaming never reaches this adapter.
    calls = adapter.calls
    for batch_size, length in ((cfg.group_size, 32), (15, cfg.chunk_length), (1, 1)):
        values = torch.from_numpy(raw[:batch_size, :length].copy()).cuda()
        state = candidate.extra_branch.initial_state(batch_size)
        actual, actual_state = candidate.extra_branch.features(values, state)
        expected, expected_state = baseline.extra_branch.features(values, state)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(actual_state, expected_state, rtol=0, atol=0)
    assert adapter.calls == calls and adapter.fallbacks == 2

    state = candidate.extra_branch.initial_state(cfg.group_size)
    x = torch.from_numpy(raw[:, : cfg.chunk_length].copy()).cuda()
    feature_times = {}
    for name, branch in (("eager", baseline.extra_branch), (mode, candidate.extra_branch)):
        synchronize()
        start = perf_counter()
        for _ in range(cfg.feature_micro_repeats):
            _, state = branch.features(x, state)
        synchronize()
        feature_times[name] = (perf_counter() - start) / cfg.feature_micro_repeats
    assert candidate.state_dict().keys() == baseline.state_dict().keys()
    write(
        f"{mode}-probe.json",
        dict(
            passed=True,
            first_call_seconds=first_seconds,
            additional_warmup_seconds=warm_seconds,
            max_errors=errors,
            real_batch_ids=ids,
            feature_seconds=feature_times,
            compiled_calls=adapter.calls,
            eager_tails=adapter.fallbacks,
            counters=counter_snapshot(),
            graph_outputs_cloned=mode == "reduce-overhead",
        ),
    )
    write(f"{mode}-progress.json", dict(phase="done", first_call_seconds=first_seconds))
    print("PROBE PASSED", mode, json.dumps(errors), flush=True)


def recipe(cfg):
    return TrainingConfig(
        batch_size=cfg.group_size,
        chunk_length=cfg.chunk_length,
        device="cuda",
        learning_rate=cfg.learning_rate,
        gradient_clip=cfg.gradient_clip,
        log_every_sequences=0,
    )


def benchmark(cfg):
    """Measure full unchanged fit_recurrent_batch, alternating every real group."""
    modes = [mode for mode in cfg.modes if (ROOT / f"{mode}-probe.json").exists()]
    names = ["eager", *modes]
    models = {name: load(cfg).network.cuda().train() for name in names}
    original = {k: v.detach().cpu().clone() for k, v in models["eager"].state_dict().items()}
    adapters, setup_times = {}, {}
    raw, _, _, _ = prefix(cfg, cfg.chunk_length)
    x = torch.from_numpy(raw).cuda()
    for mode in modes:
        adapters[mode] = CompiledChunk(models[mode].extra_branch, mode, cfg)
        synchronize()
        start = perf_counter()
        models[mode].extra_branch.features(
            x, models[mode].extra_branch.initial_state(cfg.group_size)
        )
        synchronize()
        setup_times[mode] = perf_counter() - start
        print("CACHED SETUP", mode, setup_times[mode], flush=True)
    del raw, x
    dataset = selected(cfg)
    ids = list(dataset.sequence_ids)
    warm_batches = tuple(dataset.select(ids[: cfg.group_size]))
    for name in names:
        optimizer = torch.optim.AdamW(
            models[name].parameters(), lr=cfg.learning_rate, weight_decay=0
        )
        fit_recurrent_batch(
            models[name],
            warm_batches,
            optimizer=optimizer,
            training=recipe(cfg),
            collect_predictions=True,
        )
        print("WARMED", name, flush=True)
    del optimizer, warm_batches
    times, memory, reserved, losses = ({n: [] for n in names} for _ in range(4))
    group_times = []
    trajectory = {n: 0.0 for n in modes}
    for repeat in range(cfg.repeats):
        optimizers = {}
        for name, net in models.items():
            net.load_state_dict(original)
            for parameter in net.parameters():
                parameter.grad = None
            optimizers[name] = torch.optim.AdamW(
                net.parameters(), lr=cfg.learning_rate, weight_decay=0
            )
        totals, mean_losses, peaks, cache_peaks = ({n: 0.0 for n in names} for _ in range(4))
        for group in range(cfg.groups):
            batches = tuple(
                dataset.select(ids[group * cfg.group_size : (group + 1) * cfg.group_size])
            )
            rotation = (repeat + group) % len(names)
            order = names[rotation:] + names[:rotation]
            results, measured = {}, {}
            for name in order:
                gc.collect()
                synchronize()
                torch.cuda.reset_peak_memory_stats()
                start = perf_counter()
                result = fit_recurrent_batch(
                    models[name],
                    batches,
                    optimizer=optimizers[name],
                    training=recipe(cfg),
                    collect_predictions=True,
                )
                synchronize()
                seconds = perf_counter() - start
                results[name] = result
                measured[name] = seconds
                totals[name] += seconds
                mean_losses[name] += result.statistics.loss_total / result.statistics.elements
                peaks[name] = max(peaks[name], torch.cuda.max_memory_allocated() / 1024**2)
                cache_peaks[name] = max(
                    cache_peaks[name], torch.cuda.max_memory_reserved() / 1024**2
                )
                print("GROUP", repeat, group, name, seconds, flush=True)
            expected = np.stack(results["eager"].predictions)
            for name in modes:
                trajectory[name] = max(
                    trajectory[name],
                    float(np.max(np.abs(np.stack(results[name].predictions) - expected))),
                )
            group_times.append(dict(repeat=repeat, group=group, seconds=measured))
            del batches, results, expected
        for name in names:
            times[name].append(totals[name])
            losses[name].append(mean_losses[name] / cfg.groups)
            memory[name].append(peaks[name])
            reserved[name].append(cache_peaks[name])
        write(
            "benchmark-partial.json", dict(seconds=times, peak_allocated_mib=memory, losses=losses)
        )
        del optimizers
    write(
        "benchmark.json",
        dict(
            seconds=times,
            medians={n: median(t) for n, t in times.items()},
            peak_allocated_mib=memory,
            peak_reserved_mib=reserved,
            group_mean_losses=losses,
            max_training_trajectory_difference=trajectory,
            cached_setup_seconds=setup_times,
            per_group=group_times,
            real_batch_ids=ids,
            events_per_pass=len(ids) * 20000,
            repeats=cfg.repeats,
            compiled_counters=counter_snapshot(),
            routing={
                n: dict(compiled=a.calls, eager_tails=a.fallbacks) for n, a in adapters.items()
            },
        ),
    )


def run_child(cfg, phase, mode=None):
    """Bound owned process groups; do not leave compiler subprocesses on timeout."""
    name = mode if phase == "probe" else phase
    command = [sys.executable, "-u", "-B", str(Path(__file__).resolve()), phase]
    if mode is not None:
        command += ["--mode", mode]
    environment = os.environ.copy()
    environment["TORCHINDUCTOR_COMPILE_THREADS"] = str(cfg.compile_threads)
    environment["TORCHINDUCTOR_CACHE_DIR"] = str(ROOT / "cache")
    environment["TRITON_CACHE_DIR"] = str(ROOT / "triton-cache")
    with (ROOT / f"{name}.log").open("w") as log:
        worker = subprocess.Popen(
            command, stdout=log, stderr=subprocess.STDOUT, env=environment, start_new_session=True
        )
        start = perf_counter()
        limit = cfg.probe_timeout_seconds if phase == "probe" else cfg.benchmark_timeout_seconds
        timeout_reason = None
        while worker.poll() is None:
            if perf_counter() - start > limit:
                timeout_reason = "worker deadline"
            progress = ROOT / f"{name}-progress.json"
            if phase == "probe" and progress.exists():
                status = json.loads(progress.read_text())
                if (
                    status["phase"] == "first_compile"
                    and perf_counter() - status["monotonic"] > cfg.first_compile_timeout_seconds
                ):
                    timeout_reason = "first compilation deadline"
            if timeout_reason:
                os.killpg(worker.pid, signal.SIGTERM)
                try:
                    worker.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(worker.pid, signal.SIGKILL)
                    worker.wait(timeout=5)
                break
            sleep(0.25)
        result = dict(
            phase=phase,
            mode=mode,
            returncode=worker.returncode,
            seconds=perf_counter() - start,
            timeout=timeout_reason,
        )
    print("CHILD", json.dumps(result), flush=True)
    return result


def main(cfg):
    write(
        "manifest.json",
        dict(
            configuration=OmegaConf.to_container(cfg, resolve=True),
            torch=torch.__version__,
            cuda=torch.version.cuda,
            source_sha256={
                name: hashlib.sha256((Path(cfg.project_root) / name).read_bytes()).hexdigest()
                for name in [
                    "src/hft/models/deeplob.py",
                    "src/hft/models/training.py",
                    str(Path(__file__).relative_to(Path(cfg.project_root))),
                ]
            },
        ),
    )
    # Two compiler frontends are isolated from one another, with separate cold caches.
    results = []
    for mode in cfg.modes:
        results.append(run_child(cfg, "probe", mode))
        write("process-results.json", results)
    results.append(run_child(cfg, "benchmark"))
    write("process-results.json", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["run", "probe", "benchmark"])
    parser.add_argument("--mode")
    args = parser.parse_args()
    cfg = setup()
    try:
        if args.phase == "run":
            main(cfg)
        elif args.phase == "probe":
            probe(cfg, args.mode)
        else:
            benchmark(cfg)
    except BaseException as error:
        write(
            f"{args.mode or args.phase}-error.json",
            dict(error=repr(error), traceback=traceback.format_exc()),
        )
        raise
