"""Throwaway grouped-validation spike; does not modify the hft package."""

import gc
import hashlib
import json
import statistics
import subprocess
import time
from copy import deepcopy
from itertools import islice
from pathlib import Path

import numpy as np
import pyarrow as pa
import torch
from omegaconf import OmegaConf

from hft.data.datasets import SequenceDataset
from hft.evaluation.evaluator import evaluate_validation
from hft.models.artifacts import load_model
from hft.models.base import PredictionBatch
from hft.utils import GlobalAccumulator

RUN = Path(__file__).resolve().parent


def write(name, value):
    (RUN / name).write_text(json.dumps(value, indent=2) + "\n")


def digest_network(network):
    result = hashlib.sha256()
    for name, value in network.state_dict().items():
        result.update(name.encode())
        result.update(value.detach().cpu().contiguous().numpy().tobytes())
    return result.hexdigest()


def grouped_predict(owner, data, group_size, chunk_length):
    """Mirror the current predictor, replacing one stream with independent streams."""
    if not owner.fitted:
        raise ValueError("fit or load the model before prediction")
    device = next(owner.network.parameters()).device
    network = deepcopy(owner.network).to(device).eval()
    seen = set()
    iterator = iter(data)
    while group := tuple(islice(iterator, group_size)):
        for batch in group:
            owner.validate_batch(batch)
            if batch.seq_ix in seen:
                raise ValueError("duplicate sequence ID")
            seen.add(batch.seq_ix)
        state = network.initial_state(len(group))
        predictions = np.empty((len(group), len(group[0].steps), 2), np.float32)
        with torch.inference_mode():
            for start in range(0, len(group[0].steps), chunk_length):
                stop = min(start + chunk_length, len(group[0].steps))
                features = torch.from_numpy(
                    np.stack([batch.features[start:stop] for batch in group])
                ).to(device)
                output, state = network(features, state)
                predictions[:, start:stop] = output.cpu().numpy()
        for batch, prediction in zip(group, predictions, strict=True):
            if not np.isfinite(prediction).all():
                raise ValueError("model produced nonfinite predictions")
            yield PredictionBatch(batch, prediction.copy())


class GroupedView:
    """Experiment-only view accepted by the existing validation evaluator."""

    def __init__(self, owner, group_size, chunk_length):
        self.owner = owner
        self.network = owner.network
        self.fitted = owner.fitted
        self.group_size = group_size
        self.chunk_length = chunk_length

    def predict(self, data):
        return grouped_predict(self.owner, data, self.group_size, self.chunk_length)


def predictions_and_metric(outputs):
    accumulator = GlobalAccumulator()
    predictions, ids = [], []
    for output in outputs:
        batch = output.sequence
        accumulator.add(batch.targets, output.predictions, batch.need_prediction & batch.is_scored)
        predictions.append(output.predictions)
        ids.append(batch.seq_ix)
    return np.stack(predictions), ids, accumulator.result()


def correctness(owner, batches, cfg):
    # Arrange: same loaded weights/data, eager float32, original predictor as reference.
    weights_before = digest_network(owner.network)
    mode_before = owner.network.training
    cpu_rng = torch.get_rng_state().clone()
    cuda_rng = torch.cuda.get_rng_state().clone()
    reference, ids, metric = predictions_and_metric(owner.predict(batches))
    reports = {}

    # Act: group-size one control and larger groups, including incomplete final groups.
    for size in cfg.group_sizes:
        actual, actual_ids, actual_metric = predictions_and_metric(
            grouped_predict(owner, batches, size, cfg.chunk_length)
        )
        delta = actual - reference
        wp_delta = actual_metric["weighted_pearson"] - metric["weighted_pearson"]
        reports[str(size)] = dict(
            prediction_max_abs=float(np.abs(delta).max()),
            prediction_mean_abs=float(np.abs(delta).mean()),
            exact_predictions=bool(np.array_equal(actual, reference)),
            weighted_pearson=actual_metric["weighted_pearson"],
            weighted_pearson_delta=wp_delta,
            final_group_size=len(batches) % size or size,
        )

        # Assert: all events, source order, official metric/masks and independent states.
        assert actual_ids == ids
        np.testing.assert_allclose(
            actual, reference, atol=cfg.prediction_atol, rtol=cfg.prediction_rtol
        )
        assert abs(wp_delta) <= cfg.metric_atol
        assert actual_metric["selected_rows"] == metric["selected_rows"]
        if size == 1:
            assert np.array_equal(actual, reference)
    # Arrange: reverse two independent streams to expose accidental shared history.
    reverse = tuple(reversed(batches[:2]))
    # Act
    reordered, reordered_ids, _ = predictions_and_metric(
        grouped_predict(owner, reverse, 2, cfg.chunk_length)
    )
    # Assert
    assert reordered_ids == list(reversed(ids[:2]))
    np.testing.assert_allclose(
        reordered, reference[:2][::-1], atol=cfg.prediction_atol, rtol=cfg.prediction_rtol
    )
    assert digest_network(owner.network) == weights_before
    assert owner.network.training == mode_before
    assert torch.equal(cpu_rng, torch.get_rng_state())
    assert torch.equal(cuda_rng, torch.cuda.get_rng_state())
    return dict(
        passed=True,
        reference_metric=metric,
        groups=reports,
        reordered_streams_passed=True,
        weights_mode_rng_preserved=True,
    )


def timed_validation(owner, source, size, cfg):
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    view = owner if size == 0 else GroupedView(owner, size, cfg.chunk_length)
    start = time.perf_counter()
    report = evaluate_validation(
        view, source, epoch=1, train_batches_seen=0, artifact=None, scope="limited"
    )
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    return dict(
        seconds=seconds,
        report=report,
        peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
        incremental_peak_mib=(torch.cuda.max_memory_allocated() - before) / 2**20,
        peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
    )


def benchmark(owner, source, cfg):
    variants = [0, *[size for size in cfg.group_sizes if size > 1]]
    records = {str(size): [] for size in variants}
    warm = tuple(islice(iter(source), max(cfg.group_sizes)))
    for size in variants:
        iterator = (
            owner.predict(warm)
            if size == 0
            else grouped_predict(owner, warm, size, cfg.chunk_length)
        )
        for _ in iterator:
            pass
    del warm
    for repeat in range(cfg.repeats):
        order = variants[repeat:] + variants[:repeat]
        for size in order:
            measured = timed_validation(owner, source, size, cfg)
            records[str(size)].append(measured)
            print("TIMING", repeat, size, round(measured["seconds"], 4), flush=True)
    medians = {
        size: statistics.median(row["seconds"] for row in rows) for size, rows in records.items()
    }
    baseline = medians["0"]
    return dict(
        records=records,
        median_seconds=medians,
        reduction_percent={
            size: (baseline - value) / baseline * 100 for size, value in medians.items()
        },
    )


def main():
    cfg = OmegaConf.load(RUN / "config.yaml")
    root = Path(cfg.project_root)
    torch.set_num_threads(cfg.threads)
    torch.set_num_interop_threads(1)
    pa.set_cpu_count(cfg.arrow_threads)
    pa.set_io_thread_count(2)
    torch.manual_seed(cfg.seed)
    torch.backends.cuda.matmul.allow_tf32 = cfg.allow_tf32
    torch.backends.cudnn.allow_tf32 = cfg.allow_tf32
    torch.backends.cudnn.benchmark = False
    manifest_paths = list((root / "src/hft").rglob("*.py")) + [Path(__file__), RUN / "config.yaml"]
    for artifact in cfg.models.values():
        manifest_paths += list((root / artifact).glob("*"))
    manifest = {
        str(path): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in manifest_paths
        if path.is_file()
    }
    write("source-manifest.json", manifest)
    write(
        "initial-git.json",
        {
            "branch": subprocess.check_output(
                ["git", "branch", "--show-current"], text=True
            ).strip(),
            "status": subprocess.check_output(["git", "status", "--short"], text=True),
            "scope": "throwaway local spike only; hft sources/artifacts not edited",
        },
    )
    # Respect existing GPU work; never pause or terminate its process.
    while Path(f"/proc/{cfg.wait_pid}").exists():
        write("status.json", dict(phase="waiting_for_gpu", pid=cfg.wait_pid))
        print("WAITING", cfg.wait_pid, flush=True)
        time.sleep(10)
    occupied = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"], text=True
    ).strip()
    assert not occupied, f"GPU still occupied by another compute process: {occupied}"
    source = SequenceDataset(root / cfg.data, mask_path=root / cfg.mask).sample(
        cfg.sample_batches, cfg.seed
    )
    batches = tuple(source)
    write(
        "sample.json",
        dict(
            ids=list(source.sequence_ids),
            batches=len(batches),
            events=sum(len(batch.steps) for batch in batches),
        ),
    )
    results = {}
    for name, artifact in cfg.models.items():
        write("status.json", dict(phase="checking", model=name))
        owner = load_model(root / artifact)
        owner.network.cuda().eval()
        proof = correctness(owner, batches, cfg)
        write(f"{name}-correctness.json", proof)
        print("CORRECTNESS", name, proof["groups"], flush=True)
        write("status.json", dict(phase="benchmarking", model=name))
        timings = benchmark(owner, source, cfg)
        results[name] = dict(correctness=proof, benchmark=timings)
        write("results.json", results)
        del owner
        gc.collect()
        torch.cuda.empty_cache()
    for path, digest in manifest.items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest, path
    write(
        "status.json",
        dict(
            phase="complete",
            source_hashes_verified=True,
            gpu=torch.cuda.get_device_name(),
            torch=torch.__version__,
        ),
    )
    print("COMPLETE; SOURCE AND WEIGHTS HASHES VERIFIED", flush=True)


if __name__ == "__main__":
    try:
        main()
    except BaseException as error:
        write("status.json", dict(phase="failed", error=repr(error)))
        raise
