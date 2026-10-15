"""Bounded LightGBM CUDA smoke test and F0 throughput preflight for WSL2."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import lightgbm as lgb
import numpy as np
import psutil
import pyarrow.parquet as pq

from hft.utils import FEATURE_COLUMNS, TARGET_COLUMNS, WARMUP


SEED = 42
SEQUENCE_LENGTH = 20_000
TRAIN_BATCHES = 16
DEV_BATCHES = 4
TRAIN_ROWS_PER_BATCH = 4096
ROUNDS = 40


def stable_order(values: list[int], label: str) -> list[int]:
    return sorted(values, key=lambda value: hashlib.blake2b(f"{SEED}:{label}:{value}".encode(), digest_size=16).digest())


def dump_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")


def gpu_memory_mib() -> int | None:
    completed = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode:
        return None
    try:
        return int(completed.stdout.splitlines()[0].strip())
    except (IndexError, ValueError):
        return None


@dataclass
class MemorySampler:
    samples: list[int]
    stop: threading.Event
    thread: threading.Thread

    @classmethod
    def start(cls) -> "MemorySampler":
        samples: list[int] = []
        stop = threading.Event()

        def poll() -> None:
            while not stop.is_set():
                used = gpu_memory_mib()
                if used is not None:
                    samples.append(used)
                stop.wait(0.1)

        thread = threading.Thread(target=poll, daemon=True)
        thread.start()
        return cls(samples, stop, thread)

    def finish(self) -> dict[str, int | None]:
        self.stop.set()
        self.thread.join(timeout=2)
        return {"samples": len(self.samples), "peak_mib": max(self.samples) if self.samples else None, "last_mib": self.samples[-1] if self.samples else None}


class LogCollector:
    def __init__(self) -> None:
        self.messages: list[str] = []

    def info(self, message: str) -> None:
        self.messages.append(message)

    def warning(self, message: str) -> None:
        self.messages.append(message)


def read_mapping(path: Path) -> dict[int, int]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {int(key): int(value) for key, value in payload["mapping"].items()}


def read_f0_arrays(data: Path, split: Path, mapping_path: Path) -> tuple[dict[str, np.ndarray], dict[str, object]]:
    split_payload = json.loads(split.read_text(encoding="utf-8"))
    train_ids = stable_order([int(value) for value in split_payload["train"]], "lgbm-f0-train")[:TRAIN_BATCHES]
    dev_ids = stable_order([int(value) for value in split_payload["selection"]], "lgbm-f0-dev")[:DEV_BATCHES]
    mapping = read_mapping(mapping_path)
    if not set(train_ids + dev_ids).issubset(mapping):
        raise ValueError("fixed split identifiers are absent from row-group mapping")
    parquet = pq.ParquetFile(data)
    sampled_steps = np.linspace(WARMUP, SEQUENCE_LENGTH - 1, TRAIN_ROWS_PER_BATCH, dtype=np.int64)
    columns = ["seq_ix", "step_in_seq", "need_prediction", *FEATURE_COLUMNS, *TARGET_COLUMNS]

    train_x: list[np.ndarray] = []
    train_y: list[np.ndarray] = []
    dev_x: list[np.ndarray] = []
    dev_y: list[np.ndarray] = []
    dev_seq: list[np.ndarray] = []
    dev_step: list[np.ndarray] = []
    started = time.perf_counter()
    for seq_ix in train_ids:
        table = parquet.read_row_group(mapping[seq_ix], columns=columns, use_threads=False)
        steps = table["step_in_seq"].to_numpy()
        need = table["need_prediction"].to_numpy().astype(bool)
        if not np.array_equal(steps, np.arange(SEQUENCE_LENGTH)) or not np.all(need[WARMUP:]):
            raise ValueError(f"sequence contract failed for train batch {seq_ix}")
        train_x.append(np.column_stack([table[name].to_numpy()[sampled_steps] for name in FEATURE_COLUMNS]).astype(np.float32))
        train_y.append(np.column_stack([table[name].to_numpy()[sampled_steps] for name in TARGET_COLUMNS]).astype(np.float32))
    for seq_ix in dev_ids:
        table = parquet.read_row_group(mapping[seq_ix], columns=columns, use_threads=False)
        steps = table["step_in_seq"].to_numpy()
        need = table["need_prediction"].to_numpy().astype(bool)
        if not np.array_equal(steps, np.arange(SEQUENCE_LENGTH)) or not np.all(need[WARMUP:]):
            raise ValueError(f"sequence contract failed for dev batch {seq_ix}")
        valid = np.flatnonzero(need)
        dev_x.append(np.column_stack([table[name].to_numpy()[valid] for name in FEATURE_COLUMNS]).astype(np.float32))
        dev_y.append(np.column_stack([table[name].to_numpy()[valid] for name in TARGET_COLUMNS]).astype(np.float32))
        dev_seq.append(np.full(len(valid), seq_ix, dtype=np.int32))
        dev_step.append(steps[valid].astype(np.int32))
    read_seconds = time.perf_counter() - started
    arrays = {
        "x_train": np.concatenate(train_x),
        "y_train": np.concatenate(train_y),
        "x_dev": np.concatenate(dev_x),
        "y_dev": np.concatenate(dev_y),
        "dev_seq_ix": np.concatenate(dev_seq),
        "dev_step_in_seq": np.concatenate(dev_step),
    }
    manifest: dict[str, object] = {
        "seed": SEED,
        "train_role_batches": train_ids,
        "selection_role_batches": dev_ids,
        "train_rows_per_batch": TRAIN_ROWS_PER_BATCH,
        "train_rows": len(arrays["x_train"]),
        "dev_rows": len(arrays["x_dev"]),
        "feature_schema": FEATURE_COLUMNS,
        "target_schema": TARGET_COLUMNS,
        "warmup": WARMUP,
        "windows_parquet_read_and_f0_preparation_seconds": read_seconds,
    }
    return arrays, manifest


def construct_dataset(x: np.ndarray, y: np.ndarray) -> tuple[lgb.Dataset, float]:
    dataset = lgb.Dataset(x, label=y, free_raw_data=False)
    started = time.perf_counter()
    dataset.construct()
    return dataset, time.perf_counter() - started


def train_once(params: dict[str, object], train_set: lgb.Dataset, dev_set: lgb.Dataset, rounds: int) -> tuple[lgb.Booster, float, dict[str, int | None]]:
    before_mib = gpu_memory_mib() if params["device_type"] == "cuda" else None
    started = time.perf_counter()
    model = lgb.train(params, train_set, num_boost_round=rounds, valid_sets=[dev_set], valid_names=["dev"])
    seconds = time.perf_counter() - started
    after_mib = gpu_memory_mib() if params["device_type"] == "cuda" else None
    memory = {
        "samples": 2 if params["device_type"] == "cuda" else 0,
        "before_mib": before_mib,
        "after_mib": after_mib,
        "peak_mib": max(value for value in (before_mib, after_mib) if value is not None) if any(value is not None for value in (before_mib, after_mib)) else None,
    }
    return model, seconds, memory


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--mapping", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--local-cache", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    args.local_cache.parent.mkdir(parents=True, exist_ok=True)
    np.random.seed(SEED)
    collector = LogCollector()
    lgb.register_logger(collector)
    process = psutil.Process()
    initial_rss = process.memory_info().rss

    smoke_x = np.random.default_rng(SEED).normal(size=(1024, 16)).astype(np.float32)
    smoke_y = (smoke_x[:, 0] - 0.3 * smoke_x[:, 1]).astype(np.float32)
    smoke_set, smoke_construct = construct_dataset(smoke_x, smoke_y)
    smoke_model, smoke_train, smoke_memory = train_once(
        {"objective": "regression", "metric": "l2", "device_type": "cuda", "gpu_device_id": 0, "seed": SEED, "verbosity": 1},
        smoke_set,
        smoke_set,
        8,
    )
    smoke_prediction = smoke_model.predict(smoke_x)
    if smoke_model.current_iteration() != 8 or smoke_prediction.shape != (1024,) or not np.isfinite(smoke_prediction).all():
        raise RuntimeError("CUDA smoke test did not produce a valid eight-round model and predictions")

    arrays, manifest = read_f0_arrays(args.data, args.split, args.mapping)
    staged_started = time.perf_counter()
    np.savez(args.local_cache, **arrays)
    staging_write_seconds = time.perf_counter() - staged_started
    staged_load_started = time.perf_counter()
    with np.load(args.local_cache) as staged:
        arrays = {name: staged[name] for name in staged.files}
    staging_load_seconds = time.perf_counter() - staged_load_started

    gpu_train, gpu_train_construct = construct_dataset(arrays["x_train"], arrays["y_train"][:, 0])
    gpu_dev, gpu_dev_construct = construct_dataset(arrays["x_dev"], arrays["y_dev"][:, 0])
    gpu_params: dict[str, object] = {
        "objective": "regression",
        "metric": "l2",
        "device_type": "cuda",
        "gpu_device_id": 0,
        "seed": SEED,
        "verbosity": 1,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "min_data_in_leaf": 200,
        "num_threads": 1,
    }
    gpu_model, gpu_train_seconds, gpu_memory = train_once(gpu_params, gpu_train, gpu_dev, ROUNDS)
    gpu_prediction = gpu_model.predict(arrays["x_dev"])
    if gpu_model.current_iteration() != ROUNDS or not np.isfinite(gpu_prediction).all():
        raise RuntimeError("CUDA F0 run did not produce a valid model and predictions")

    cpu_train, cpu_train_construct = construct_dataset(arrays["x_train"], arrays["y_train"][:, 0])
    cpu_dev, cpu_dev_construct = construct_dataset(arrays["x_dev"], arrays["y_dev"][:, 0])
    cpu_model, cpu_train_seconds, _ = train_once({**gpu_params, "device_type": "cpu", "verbosity": -1}, cpu_train, cpu_dev, 8)
    cpu_prediction = cpu_model.predict(arrays["x_dev"])
    if cpu_model.current_iteration() != 8 or not np.isfinite(cpu_prediction).all():
        raise RuntimeError("CPU control did not produce a valid model and predictions")

    np.savez_compressed(
        args.output / "f0_dev_predictions_t0.npz",
        seq_ix=arrays["dev_seq_ix"],
        step_in_seq=arrays["dev_step_in_seq"],
        y_true_t0=arrays["y_dev"][:, 0],
        y_pred_t0=gpu_prediction.astype(np.float32),
    )
    log_messages = collector.messages
    cuda_messages = [message for message in log_messages if "cuda" in message.lower() or "gpu" in message.lower()]
    compute_seconds_per_fit = gpu_train_construct + gpu_dev_construct + gpu_train_seconds
    f0_lower_bound_ten = manifest["windows_parquet_read_and_f0_preparation_seconds"] + staging_write_seconds + staging_load_seconds + 10 * compute_seconds_per_fit
    result: dict[str, object] = {
        "experiment_id": "hft-micro-ubuntu24-cuda-preflight-v4",
        "status": "completed",
        "lightgbm_version": lgb.__version__,
        "lightgbm_package": str(Path(lgb.__file__).resolve()),
        "seed": SEED,
        "backend": "cuda",
        "cuda_smoke": {"rounds": 8, "dataset_construct_seconds": smoke_construct, "training_seconds": smoke_train, "prediction_rows": len(smoke_prediction), "gpu_memory": smoke_memory},
        "f0": {
            **manifest,
            "local_cache": str(args.local_cache),
            "local_cache_write_seconds": staging_write_seconds,
            "local_cache_load_seconds": staging_load_seconds,
            "transfer_windows_to_wsl_seconds": 0.0,
            "gpu_rounds": ROUNDS,
            "gpu_train_dataset_construct_seconds": gpu_train_construct,
            "gpu_dev_dataset_construct_seconds": gpu_dev_construct,
            "gpu_training_seconds": gpu_train_seconds,
            "gpu_boosting_rounds_per_second": ROUNDS / gpu_train_seconds,
            "gpu_end_to_end_dataset_and_training_seconds": compute_seconds_per_fit,
            "gpu_memory": gpu_memory,
            "cpu_control_rounds": 8,
            "cpu_control_dataset_construct_seconds": cpu_train_construct + cpu_dev_construct,
            "cpu_control_training_seconds": cpu_train_seconds,
            "cpu_control_rounds_per_second": 8 / cpu_train_seconds,
            "f0_equivalent_ten_fit_lower_bound_seconds": f0_lower_bound_ten,
            "f0_equivalent_ten_fit_lower_bound_minutes": f0_lower_bound_ten / 60.0,
            "prediction_artifact": str(args.output / "f0_dev_predictions_t0.npz"),
        },
        "resource_usage": {"process_rss_initial_bytes": initial_rss, "process_rss_final_bytes": process.memory_info().rss},
        "cuda_log_messages": cuda_messages,
        "note": "The ten-fit estimate is F0-equivalent serial compute plus one observed source-preparation and local-staging pass; it excludes unimplemented F1-F4 feature-engineering costs.",
    }
    dump_json(args.output / "preflight.json", result)
    dump_json(args.output / "experiment_manifest.json", manifest)
    with (args.output / "experiments.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({
            "kind": "lightgbm_cuda_preflight",
            "rounds": ROUNDS,
            "status": "completed",
            "train_rows": int(arrays["x_train"].shape[0]),
            "dev_rows": int(arrays["x_dev"].shape[0]),
            "gpu_train_seconds": gpu_train_seconds,
        }, sort_keys=True) + "\n")
    (args.output / "lightgbm_cuda.log").write_text("\n".join(log_messages), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
