"""Bounded Windows CatBoost GPU preflight on the fixed F0 feature-matrix sample."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import threading
import time
from pathlib import Path

import numpy as np
import psutil
import pyarrow.parquet as pq
from catboost import CatBoostRegressor

from hft.utils import FEATURE_COLUMNS, GlobalAccumulator, TARGET_COLUMNS, WARMUP


SEED = 42
SEQUENCE_LENGTH = 20_000
TRAIN_SEQUENCES = 128
DEV_SEQUENCES = 32
TRAIN_ROWS_PER_SEQUENCE = 4_096
ITERATIONS = 50


def dump_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")


def stable_order(values: list[int], label: str) -> list[int]:
    return sorted(values, key=lambda value: hashlib.blake2b(f"{SEED}:{label}:{value}".encode(), digest_size=16).digest())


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


class GpuSampler:
    def __init__(self) -> None:
        self.values: list[int] = []
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._poll, daemon=True)

    def _poll(self) -> None:
        while not self.stop.is_set():
            value = gpu_memory_mib()
            if value is not None:
                self.values.append(value)
            self.stop.wait(0.2)

    def __enter__(self) -> "GpuSampler":
        self.thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.stop.set()
        self.thread.join(timeout=3)

    def result(self) -> dict[str, int | None]:
        return {
            "samples": len(self.values),
            "before_mib": self.values[0] if self.values else None,
            "peak_mib": max(self.values) if self.values else None,
            "after_mib": self.values[-1] if self.values else None,
        }


def read_mapping(path: Path) -> dict[int, int]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {int(key): int(value) for key, value in payload["mapping"].items()}


def read_sequence(parquet: pq.ParquetFile, row_group: int) -> tuple[int, np.ndarray, np.ndarray, np.ndarray]:
    table = parquet.read_row_group(
        row_group,
        columns=["seq_ix", "step_in_seq", "need_prediction", *FEATURE_COLUMNS, *TARGET_COLUMNS],
        use_threads=False,
    )
    seq_ix = int(table["seq_ix"][0].as_py())
    steps = table["step_in_seq"].to_numpy()
    need = table["need_prediction"].to_numpy().astype(bool)
    if not np.array_equal(steps, np.arange(SEQUENCE_LENGTH)) or not np.array_equal(need, steps >= WARMUP):
        raise ValueError(f"sequence contract failed for {seq_ix}")
    features = np.column_stack([table[column].to_numpy() for column in FEATURE_COLUMNS]).astype(np.float32)
    targets = np.column_stack([table[column].to_numpy() for column in TARGET_COLUMNS]).astype(np.float32)
    return seq_ix, features, targets, need


def collect_f0(
    data: Path, split: Path, mapping_path: Path
) -> tuple[dict[str, np.ndarray], dict[str, object], float]:
    split_payload = json.loads(split.read_text(encoding="utf-8"))
    train_ids = stable_order([int(value) for value in split_payload["train"]], "feature-matrix-train")[:TRAIN_SEQUENCES]
    dev_ids = stable_order([int(value) for value in split_payload["selection"]], "feature-matrix-dev")[:DEV_SEQUENCES]
    mapping = read_mapping(mapping_path)
    if not set(train_ids + dev_ids).issubset(mapping):
        raise ValueError("fixed split identifiers absent from row-group index")
    parquet = pq.ParquetFile(data)
    sampled_steps = np.linspace(WARMUP, SEQUENCE_LENGTH - 1, TRAIN_ROWS_PER_SEQUENCE, dtype=np.int64)
    x_train: list[np.ndarray] = []
    y_train: list[np.ndarray] = []
    x_dev: list[np.ndarray] = []
    y_dev: list[np.ndarray] = []
    dev_seq: list[np.ndarray] = []
    dev_step: list[np.ndarray] = []
    started = time.perf_counter()
    for seq_ix in train_ids:
        _, features, targets, _ = read_sequence(parquet, mapping[seq_ix])
        x_train.append(features[sampled_steps])
        y_train.append(targets[sampled_steps])
    for seq_ix in dev_ids:
        sequence, features, targets, need = read_sequence(parquet, mapping[seq_ix])
        x_dev.append(features[need])
        y_dev.append(targets[need])
        dev_seq.append(np.full(need.sum(), sequence, dtype=np.int32))
        dev_step.append(np.flatnonzero(need).astype(np.int32))
    read_seconds = time.perf_counter() - started
    arrays = {
        "x_train": np.concatenate(x_train),
        "y_train": np.concatenate(y_train),
        "x_dev": np.concatenate(x_dev),
        "y_dev": np.concatenate(y_dev),
        "dev_seq_ix": np.concatenate(dev_seq),
        "dev_step_in_seq": np.concatenate(dev_step),
    }
    manifest: dict[str, object] = {
        "seed": SEED,
        "split": str(split.resolve()),
        "data": str(data.resolve()),
        "mapping": str(mapping_path.resolve()),
        "feature_set": "F0",
        "feature_schema": FEATURE_COLUMNS,
        "target_schema": list(TARGET_COLUMNS),
        "train_role": "train",
        "dev_role": "selection",
        "holdout_read": False,
        "train_sequence_ids": train_ids,
        "dev_sequence_ids": dev_ids,
        "train_sequences": len(train_ids),
        "dev_sequences": len(dev_ids),
        "train_rows_per_sequence": TRAIN_ROWS_PER_SEQUENCE,
        "train_sampling": "np.linspace over post-warm-up rows; target-independent",
        "dev_sampling": "all need_prediction rows after warm-up",
        "warmup": WARMUP,
    }
    return arrays, manifest, read_seconds


def smoke_test() -> dict[str, object]:
    rng = np.random.default_rng(SEED)
    x = rng.normal(size=(2048, 16)).astype(np.float32)
    y = (0.4 * x[:, 0] - 0.2 * x[:, 1] + rng.normal(scale=0.1, size=len(x))).astype(np.float32)
    model = CatBoostRegressor(
        loss_function="RMSE", task_type="GPU", devices="0", iterations=8,
        depth=6, learning_rate=0.05, random_seed=SEED, verbose=False,
        allow_writing_files=False,
    )
    with GpuSampler() as sampler:
        started = time.perf_counter()
        model.fit(x, y)
        elapsed = time.perf_counter() - started
    prediction = model.predict(x[:32])
    if not np.isfinite(prediction).all():
        raise RuntimeError("CatBoost GPU smoke produced non-finite predictions")
    memory = sampler.result()
    if memory["peak_mib"] is None or memory["before_mib"] is None or memory["peak_mib"] <= memory["before_mib"]:
        raise RuntimeError("CatBoost smoke did not show GPU memory use")
    return {"rows": len(x), "features": x.shape[1], "iterations": 8, "seconds": elapsed, "memory": memory, "prediction_mean": float(np.mean(prediction))}


def rescore_predictions(path: Path) -> dict[str, float | int | str | list[float]]:
    with np.load(path) as saved:
        seq_ix = saved["seq_ix"]
        step = saved["step_in_seq"]
        targets = saved["targets"]
        predictions = saved["predictions"]
    accumulator = GlobalAccumulator()
    for sequence in np.unique(seq_ix):
        selected = seq_ix == sequence
        target_full = np.zeros((SEQUENCE_LENGTH, 2), dtype=np.float32)
        prediction_full = np.zeros((SEQUENCE_LENGTH, 2), dtype=np.float32)
        target_full[step[selected]] = targets[selected]
        prediction_full[step[selected]] = predictions[selected]
        mask = np.zeros(SEQUENCE_LENGTH, dtype=bool)
        mask[step[selected]] = True
        accumulator.add(target_full, prediction_full, mask)
    return accumulator.result()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--mapping", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--experiment-id", required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    process = psutil.Process()
    started = time.perf_counter()
    smoke = smoke_test()
    arrays, manifest, preparation_seconds = collect_f0(args.data, args.split, args.mapping)
    dump_json(args.output / "experiment_manifest.json", manifest)
    config = {
        "loss_function": "RMSE", "task_type": "GPU", "devices": "0", "iterations": ITERATIONS,
        "depth": 6, "learning_rate": 0.05, "random_seed": SEED,
        "verbose": False, "allow_writing_files": False, "use_best_model": False,
    }
    predictions = np.empty_like(arrays["y_dev"], dtype=np.float32)
    fits: dict[str, object] = {}
    for side, target in enumerate(TARGET_COLUMNS):
        model = CatBoostRegressor(**config)
        with GpuSampler() as sampler:
            fit_started = time.perf_counter()
            model.fit(arrays["x_train"], arrays["y_train"][:, side], eval_set=(arrays["x_dev"], arrays["y_dev"][:, side]))
            fit_seconds = time.perf_counter() - fit_started
        prediction_started = time.perf_counter()
        predictions[:, side] = model.predict(arrays["x_dev"])
        prediction_seconds = time.perf_counter() - prediction_started
        model_path = args.output / f"catboost_{target}.cbm"
        model.save_model(model_path)
        fits[target] = {
            "iterations": model.tree_count_, "fit_seconds": fit_seconds,
            "prediction_seconds": prediction_seconds, "model_path": str(model_path),
            "gpu_memory": sampler.result(),
        }
    if not np.isfinite(predictions).all():
        raise RuntimeError("CatBoost F0 benchmark produced non-finite predictions")
    prediction_path = args.output / "dev_predictions.npz"
    np.savez_compressed(
        prediction_path,
        seq_ix=arrays["dev_seq_ix"], step_in_seq=arrays["dev_step_in_seq"],
        targets=arrays["y_dev"], predictions=predictions,
    )
    score = rescore_predictions(prediction_path)
    ten_fit_seconds = preparation_seconds + 5 * (float(fits["t0"]["fit_seconds"]) + float(fits["t1"]["fit_seconds"]))
    result: dict[str, object] = {
        "experiment_id": args.experiment_id,
        "status": "completed", "seed": SEED, "backend": "catboost_gpu", "catboost_version": __import__("catboost").__version__,
        "feature_schema_id": "F0-raw-112", "config": config, "smoke": smoke,
        "preparation_seconds": preparation_seconds, "fits": fits, "metrics": score,
        "prediction_artifact": str(prediction_path), "prediction_rescore": score,
        "ten_fit_f0_equivalent_estimate_seconds": ten_fit_seconds,
        "ten_fit_f0_equivalent_estimate_minutes": ten_fit_seconds / 60.0,
        "resource_usage": {"process_rss_final_bytes": process.memory_info().rss},
        "wall_seconds": time.perf_counter() - started,
        "note": "The ten-fit estimate is one observed F0 preparation pass plus five serial t0/t1 pairs. It excludes unimplemented F1-F4 feature-engineering costs.",
    }
    dump_json(args.output / "preflight.json", result)
    with (args.output / "experiments.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({
            "experiment_id": result["experiment_id"], "status": result["status"], "seed": SEED,
            "backend": result["backend"], "feature_schema_id": result["feature_schema_id"],
            "train_sequences": manifest["train_sequences"], "dev_sequences": manifest["dev_sequences"],
            "train_rows": int(arrays["x_train"].shape[0]), "dev_rows": int(arrays["x_dev"].shape[0]),
            "global_wp": score["weighted_pearson"], "t0_wp": score["t0"], "t1_wp": score["t1"],
            "artifact": str(args.output / "preflight.json"), "prediction_artifact": str(prediction_path),
        }, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
