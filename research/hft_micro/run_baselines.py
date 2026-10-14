"""Bounded, causal HFT MICRO baseline experiments.

The runner reads complete Parquet row groups without materializing another data
set.  It is intentionally a small preliminary study: a deterministic prefix of
the fixed train split and a fixed selection subset are used for every run.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

from hft.utils import FEATURE_COLUMNS, GlobalAccumulator, TARGET_COLUMNS, WARMUP, weighted_pearson


SEQUENCE_LENGTH = 20_000
LAGS = (1, 4, 16, 64)
EXPERIMENT_SEED = 20261015
TRAIN_SEQUENCES = 256
SELECTION_SEQUENCES = 64
TRAIN_STRIDE = 32
EPS = 1e-6


def stable_order(values: list[int], seed: int, label: str) -> list[int]:
    return sorted(values, key=lambda value: hashlib.blake2b(f"{seed}:{label}:{value}".encode(), digest_size=16).digest())


def json_dump(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def group_indices(include_i1: bool) -> np.ndarray:
    return np.asarray([i for i, name in enumerate(FEATURE_COLUMNS) if include_i1 or not name.startswith("i1_")], dtype=np.int64)


def prior_stats(x: np.ndarray, lag: int) -> tuple[np.ndarray, np.ndarray]:
    """Mean/std of x[max(0, t-lag):t], excluding current and future rows."""
    n, width = x.shape
    sums = np.vstack((np.zeros((1, width), dtype=np.float64), np.cumsum(x, axis=0, dtype=np.float64)))
    squares = np.vstack((np.zeros((1, width), dtype=np.float64), np.cumsum(np.square(x, dtype=np.float64), axis=0)))
    right = np.arange(n)
    left = np.maximum(0, right - lag)
    count = (right - left).astype(np.float64)
    safe = np.maximum(count, 1.0)[:, None]
    mean = (sums[right] - sums[left]) / safe
    variance = np.maximum((squares[right] - squares[left]) / safe - np.square(mean), 0.0)
    # A row with no earlier observation must not obtain a statistic from itself.
    mean[count == 0] = 0.0
    return mean.astype(np.float32), np.sqrt(variance, dtype=np.float64).astype(np.float32)


def make_features(raw: np.ndarray, representation: str, indices: np.ndarray) -> np.ndarray:
    x = raw[:, indices].astype(np.float32, copy=False)
    if representation == "current":
        return x
    pieces: list[np.ndarray] = []
    if representation == "temporal_full":
        pieces.append(x)
    for lag in LAGS:
        delta = np.zeros_like(x)
        delta[lag:] = x[lag:] - x[:-lag]
        mean, std = prior_stats(x, lag)
        pieces.extend((delta, mean, std))
    return np.concatenate(pieces, axis=1)


def read_index(parquet: pq.ParquetFile, cache: Path) -> dict[int, int]:
    if cache.exists():
        payload = json.loads(cache.read_text(encoding="utf-8"))
        if payload["row_groups"] == parquet.num_row_groups:
            return {int(key): int(value) for key, value in payload["mapping"].items()}
    col = parquet.schema_arrow.names.index("seq_ix")
    mapping: dict[int, int] = {}
    for row_group in range(parquet.num_row_groups):
        stat = parquet.metadata.row_group(row_group).column(col).statistics
        if stat is not None and stat.has_min_max:
            if int(stat.min) != int(stat.max):
                raise ValueError("seq_ix row group is not independent")
            seq_ix = int(stat.min)
        else:
            values = parquet.read_row_group(row_group, columns=["seq_ix"], use_threads=False)["seq_ix"].to_numpy()
            if len(values) != SEQUENCE_LENGTH or not np.all(values == values[0]):
                raise ValueError(f"invalid seq_ix row group {row_group}")
            seq_ix = int(values[0])
        if seq_ix in mapping:
            raise ValueError(f"duplicate seq_ix {seq_ix}")
        mapping[seq_ix] = row_group
    json_dump(cache, {"row_groups": parquet.num_row_groups, "mapping": mapping})
    return mapping


def read_sequence(parquet: pq.ParquetFile, row_group: int) -> tuple[int, np.ndarray, np.ndarray, np.ndarray]:
    table = parquet.read_row_group(row_group, columns=["seq_ix", "step_in_seq", "need_prediction", *FEATURE_COLUMNS, *TARGET_COLUMNS], use_threads=False)
    seq = int(table["seq_ix"][0].as_py())
    steps = table["step_in_seq"].to_numpy()
    need = table["need_prediction"].to_numpy().astype(bool)
    if not np.array_equal(steps, np.arange(SEQUENCE_LENGTH)) or not np.array_equal(need, steps >= WARMUP):
        raise ValueError(f"sequence contract failed for {seq}")
    x = np.column_stack([table[name].to_numpy() for name in FEATURE_COLUMNS]).astype(np.float32)
    y = np.column_stack([table[name].to_numpy() for name in TARGET_COLUMNS]).astype(np.float32)
    return seq, x, y, need


@dataclass
class Standardizer:
    count: int
    total: np.ndarray
    squares: np.ndarray

    @classmethod
    def create(cls, width: int) -> "Standardizer":
        return cls(0, np.zeros(width, dtype=np.float64), np.zeros(width, dtype=np.float64))

    def add(self, x: np.ndarray) -> None:
        self.count += len(x)
        self.total += x.sum(axis=0, dtype=np.float64)
        self.squares += np.square(x, dtype=np.float64).sum(axis=0)

    def finalize(self) -> tuple[np.ndarray, np.ndarray]:
        mean = self.total / self.count
        std = np.sqrt(np.maximum(self.squares / self.count - np.square(mean), EPS))
        return mean.astype(np.float32), std.astype(np.float32)


def calibration(parquet: pq.ParquetFile, index: dict[int, int], ids: list[int], representation: str, columns: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    standardizer: Standardizer | None = None
    ysum = np.zeros(2, dtype=np.float64)
    ycount = 0
    for seq_ix in ids:
        _, raw, y, _ = read_sequence(parquet, index[seq_ix])
        features = make_features(raw, representation, columns)[WARMUP::TRAIN_STRIDE]
        if standardizer is None:
            standardizer = Standardizer.create(features.shape[1])
        standardizer.add(features)
        ysum += y[WARMUP::TRAIN_STRIDE].sum(axis=0, dtype=np.float64)
        ycount += len(features)
    if standardizer is None:
        raise ValueError("empty training selection")
    mean, std = standardizer.finalize()
    # Fixed output centering makes an all-zero initialization valid and is train-only.
    return mean, std, (ysum / ycount).astype(np.float32), np.ones(2, dtype=np.float32)


class TorchRegressor:
    def __init__(self, width: int, kind: str, seed: int) -> None:
        torch.manual_seed(seed)
        if kind == "linear":
            self.model = torch.nn.Linear(width, 2)
        elif kind == "mlp":
            self.model = torch.nn.Sequential(torch.nn.Linear(width, 24), torch.nn.GELU(), torch.nn.Linear(24, 2))
        else:
            raise ValueError(kind)
        self.kind = kind
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=2e-3 if kind == "linear" else 1e-3, weight_decay=2e-4)

    def fit_batch(self, x: np.ndarray, y: np.ndarray) -> float:
        self.model.train()
        inputs = torch.from_numpy(x)
        targets = torch.from_numpy(y)
        self.optimizer.zero_grad(set_to_none=True)
        loss = torch.nn.functional.mse_loss(self.model(inputs), targets)
        loss.backward()
        self.optimizer.step()
        return float(loss.detach())

    def predict(self, x: np.ndarray) -> np.ndarray:
        self.model.eval()
        with torch.no_grad():
            return self.model(torch.from_numpy(x)).numpy().astype(np.float32)


def train_model(parquet: pq.ParquetFile, index: dict[int, int], ids: list[int], representation: str, columns: np.ndarray, kind: str, mean: np.ndarray, std: np.ndarray, ymean: np.ndarray) -> tuple[TorchRegressor, float, float]:
    model = TorchRegressor(len(mean), kind, EXPERIMENT_SEED)
    started = time.perf_counter()
    losses = []
    for seq_ix in ids:
        _, raw, y, _ = read_sequence(parquet, index[seq_ix])
        x = make_features(raw, representation, columns)[WARMUP::TRAIN_STRIDE]
        x = (x - mean) / std
        losses.append(model.fit_batch(x.astype(np.float32, copy=False), y[WARMUP::TRAIN_STRIDE] - ymean))
    return model, time.perf_counter() - started, float(np.mean(losses))


def evaluate(parquet: pq.ParquetFile, index: dict[int, int], ids: list[int], representation: str, columns: np.ndarray, model: TorchRegressor, mean: np.ndarray, std: np.ndarray, ymean: np.ndarray, run_dir: Path) -> dict[str, object]:
    prediction_dir = run_dir / "predictions"
    prediction_dir.mkdir(parents=True)
    accumulator = GlobalAccumulator()
    sequence_scores: list[dict[str, float | int]] = []
    started = time.perf_counter()
    for seq_ix in ids:
        seq, raw, y, need = read_sequence(parquet, index[seq_ix])
        x = (make_features(raw, representation, columns) - mean) / std
        prediction = model.predict(x.astype(np.float32, copy=False)) + ymean
        accumulator.add(y, prediction, need)
        per_t0 = weighted_pearson(y[need, 0], prediction[need, 0])
        per_t1 = weighted_pearson(y[need, 1], prediction[need, 1])
        sequence_scores.append({"seq_ix": seq, "t0": per_t0, "t1": per_t1, "weighted_pearson": (per_t0 + per_t1) / 2})
        np.savez_compressed(prediction_dir / f"seq_{seq}.npz", seq_ix=np.int64(seq), step_in_seq=np.arange(WARMUP, SEQUENCE_LENGTH), targets=y[need], predictions=prediction[need])
    elapsed = time.perf_counter() - started
    metric = accumulator.result()
    json_dump(run_dir / "per_sequence_metrics.json", sequence_scores)
    metric.update({"evaluation_kind": "local_need_prediction_all_rows", "role": "fixed_selection_subset", "sequence_count": len(ids), "elapsed_seconds": elapsed, "single_thread_cpu_inference_rows_per_second": len(ids) * SEQUENCE_LENGTH / elapsed, "per_sequence_median": float(np.median([item["weighted_pearson"] for item in sequence_scores])), "per_sequence_iqr": float(np.diff(np.percentile([item["weighted_pearson"] for item in sequence_scores], [25, 75]))[0])})
    return metric


def run_one(parquet: pq.ParquetFile, index: dict[int, int], train_ids: list[int], selection_ids: list[int], output: Path, name: str, representation: str, include_i1: bool, kind: str) -> dict[str, object]:
    run_dir = output / "runs" / name
    if run_dir.exists():
        return json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    run_dir.mkdir(parents=True)
    columns = group_indices(include_i1)
    mean, std, ymean, _ = calibration(parquet, index, train_ids, representation, columns)
    model, train_seconds, loss = train_model(parquet, index, train_ids, representation, columns, kind, mean, std, ymean)
    torch.save({"state_dict": model.model.state_dict(), "representation": representation, "include_i1": include_i1, "feature_indices": columns.tolist(), "mean": mean, "std": std, "target_mean": ymean}, run_dir / "model.pt")
    metric = evaluate(parquet, index, selection_ids, representation, columns, model, mean, std, ymean, run_dir)
    metric.update({"name": name, "model": kind, "representation": representation, "include_i1": include_i1, "input_width": int(len(mean)), "train_sequences": len(train_ids), "train_stride": TRAIN_STRIDE, "train_rows": len(train_ids) * len(range(WARMUP, SEQUENCE_LENGTH, TRAIN_STRIDE)), "train_seconds": train_seconds, "mean_train_batch_mse": loss, "seed": EXPERIMENT_SEED, "lags": list(LAGS)})
    json_dump(run_dir / "metrics.json", metric)
    return metric


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    np.random.seed(EXPERIMENT_SEED); random.seed(EXPERIMENT_SEED); torch.use_deterministic_algorithms(True, warn_only=True)
    args.output.mkdir(parents=True, exist_ok=True)
    split = json.loads(args.split.read_text(encoding="utf-8"))
    train_order = stable_order([int(value) for value in split["train"]], EXPERIMENT_SEED, "train-prefix")
    selection_order = stable_order([int(value) for value in split["selection"]], EXPERIMENT_SEED, "selection-fixed")
    train_ids, selection_ids = train_order[:TRAIN_SEQUENCES], selection_order[:SELECTION_SEQUENCES]
    if len(train_ids) != TRAIN_SEQUENCES or len(selection_ids) != SELECTION_SEQUENCES:
        raise ValueError("fixed split does not contain enough independent sequences")
    manifest = {"format_version": 1, "seed": EXPERIMENT_SEED, "data": str(args.data.resolve()), "split": str(args.split.resolve()), "train_prefix_order": train_order, "train_ids": train_ids, "selection_ids": selection_ids, "holdout_read": False, "train_sequences": TRAIN_SEQUENCES, "selection_sequences": SELECTION_SEQUENCES, "train_stride": TRAIN_STRIDE, "feature_lags": list(LAGS), "note": "row-group index may read seq_ix identifiers across the file; no holdout feature or label columns are read."}
    json_dump(args.output / "experiment_manifest.json", manifest)
    parquet = pq.ParquetFile(args.data)
    index = read_index(parquet, args.output / "row_group_index.json")
    if not set(train_ids + selection_ids).issubset(index):
        raise ValueError("split IDs absent from parquet")
    rows: list[dict[str, object]] = []
    rows.append(run_one(parquet, index, train_ids, selection_ids, args.output, "linear_current_all", "current", True, "linear"))
    rows.append(run_one(parquet, index, train_ids, selection_ids, args.output, "linear_temporal_all", "temporal_full", True, "linear"))
    rows.append(run_one(parquet, index, train_ids, selection_ids, args.output, "linear_temporal_i0_only", "temporal_full", False, "linear"))
    best = max(rows[:2], key=lambda item: float(item["weighted_pearson"]))
    rows.append(run_one(parquet, index, train_ids, selection_ids, args.output, f"mlp_{best['representation']}_all", str(best["representation"]), True, "mlp"))
    summary = [{key: item[key] for key in ("name", "model", "representation", "include_i1", "input_width", "t0", "t1", "weighted_pearson", "per_sequence_median", "per_sequence_iqr", "train_seconds", "elapsed_seconds", "single_thread_cpu_inference_rows_per_second")} for item in rows]
    json_dump(args.output / "comparison.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
