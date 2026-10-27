"""Minimal causal downstream test of frozen HFT STRUCTURE representations."""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

from hft.training import micro_baselines as base
from hft.utils import FEATURE_COLUMNS, GlobalAccumulator, WARMUP, weighted_pearson


GROUPS = {
    "i0_bid": [f"i0_p{i}" for i in range(11)],
    "i0_ask": [f"i0_p{i}" for i in range(11, 22)],
    "i1_bid": [f"i1_p{i}" for i in range(11)],
    "i1_ask": [f"i1_p{i}" for i in range(11, 22)],
}


def dump(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def fixed_structure(payload: dict[str, object]) -> dict[str, dict[str, np.ndarray]]:
    discovery = payload["discovery"]
    stability = payload["edge_stability"]
    result: dict[str, dict[str, np.ndarray]] = {}
    for group in GROUPS:
        item = discovery[group]
        edges = stability[group]["residual_graph"]["discovery_edges"]
        result[group] = {
            "beta": np.asarray(item["common_factor_beta"], dtype=np.float32),
            "threshold": np.asarray(item["large_jump_threshold_q90_discovery"], dtype=np.float32),
            "edges": np.asarray(edges, dtype=np.int64),
        }
    return result


def train_delta_scale(parquet: pq.ParquetFile, index: dict[int, int], ids: list[int]) -> tuple[np.ndarray, np.ndarray]:
    total = np.zeros(44, dtype=np.float64); squares = total.copy(); count = 0
    price_idx = np.asarray([FEATURE_COLUMNS.index(name) for names in GROUPS.values() for name in names])
    for seq_ix in ids:
        _, raw, _, _ = base.read_sequence(parquet, index[seq_ix])
        delta = np.zeros((len(raw), 44), dtype=np.float32)
        delta[1:] = raw[1:, price_idx] - raw[:-1, price_idx]
        values = delta[WARMUP::base.TRAIN_STRIDE]
        total += values.sum(axis=0, dtype=np.float64); squares += np.square(values, dtype=np.float64).sum(axis=0); count += len(values)
    mean = total / count
    std = np.sqrt(np.maximum(squares / count - np.square(mean), base.EPS))
    return mean.astype(np.float32), std.astype(np.float32)


def features(raw: np.ndarray, delta_mean: np.ndarray, delta_std: np.ndarray, structure: dict[str, dict[str, np.ndarray]], variant: str) -> np.ndarray:
    price_idx = np.asarray([FEATURE_COLUMNS.index(name) for names in GROUPS.values() for name in names])
    delta = np.zeros((len(raw), 44), dtype=np.float32)
    delta[1:] = raw[1:, price_idx] - raw[:-1, price_idx]
    z = (delta - delta_mean) / delta_std
    masks: list[np.ndarray] = []
    residuals: list[np.ndarray] = []
    graph: list[np.ndarray] = []
    cursor = 0
    for group in GROUPS:
        group_z = z[:, cursor:cursor + 11]
        parameters = structure[group]
        masks.append((np.abs(delta[:, cursor:cursor + 11]) >= parameters["threshold"]).astype(np.float32))
        common = group_z.mean(axis=1, keepdims=True)
        residual = group_z - common * parameters["beta"]
        residuals.append(residual)
        edge = parameters["edges"]
        graph.append((residual[:, edge[:, 0]] + residual[:, edge[:, 1]]) / np.sqrt(2.0))
        cursor += 11
    if variant == "raw":
        return raw
    update = np.concatenate((z, *masks), axis=1)
    if variant == "updates":
        return np.concatenate((raw, update), axis=1)
    residual = np.concatenate(residuals, axis=1)
    if variant == "residual":
        return np.concatenate((raw, update, residual), axis=1)
    if variant == "graph":
        return np.concatenate((raw, update, residual, *graph), axis=1)
    raise ValueError(variant)


def calibration(parquet: pq.ParquetFile, index: dict[int, int], ids: list[int], dmean: np.ndarray, dstd: np.ndarray, structure: dict[str, dict[str, np.ndarray]], variant: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    standardizer: base.Standardizer | None = None
    ysum = np.zeros(2, dtype=np.float64); ycount = 0; prep = 0.0
    for seq_ix in ids:
        _, raw, y, _ = base.read_sequence(parquet, index[seq_ix])
        started = time.perf_counter(); x = features(raw, dmean, dstd, structure, variant)[WARMUP::base.TRAIN_STRIDE]; prep += time.perf_counter() - started
        if standardizer is None: standardizer = base.Standardizer.create(x.shape[1])
        standardizer.add(x); ysum += y[WARMUP::base.TRAIN_STRIDE].sum(axis=0, dtype=np.float64); ycount += len(x)
    if standardizer is None: raise ValueError("empty train")
    mean, std = standardizer.finalize()
    return mean, std, (ysum / ycount).astype(np.float32), prep


def train(parquet: pq.ParquetFile, index: dict[int, int], ids: list[int], dmean: np.ndarray, dstd: np.ndarray, structure: dict[str, dict[str, np.ndarray]], variant: str, mean: np.ndarray, std: np.ndarray, ymean: np.ndarray) -> tuple[base.TorchRegressor, float, float, float]:
    model = base.TorchRegressor(len(mean), "linear", base.EXPERIMENT_SEED)
    started = time.perf_counter(); prep = 0.0; losses = []
    for seq_ix in ids:
        _, raw, y, _ = base.read_sequence(parquet, index[seq_ix])
        tick = time.perf_counter(); x = features(raw, dmean, dstd, structure, variant)[WARMUP::base.TRAIN_STRIDE]; prep += time.perf_counter() - tick
        losses.append(model.fit_batch(((x - mean) / std).astype(np.float32), y[WARMUP::base.TRAIN_STRIDE] - ymean))
    return model, time.perf_counter() - started, prep, float(np.mean(losses))


def evaluate(parquet: pq.ParquetFile, index: dict[int, int], ids: list[int], dmean: np.ndarray, dstd: np.ndarray, structure: dict[str, dict[str, np.ndarray]], variant: str, model: base.TorchRegressor, mean: np.ndarray, std: np.ndarray, ymean: np.ndarray, run: Path) -> dict[str, object]:
    prediction_dir = run / "predictions"; prediction_dir.mkdir(parents=True)
    acc = GlobalAccumulator(); individual = []; prep = 0.0; infer = 0.0
    for seq_ix in ids:
        seq, raw, y, need = base.read_sequence(parquet, index[seq_ix])
        tick = time.perf_counter(); x = features(raw, dmean, dstd, structure, variant); prep += time.perf_counter() - tick
        tick = time.perf_counter(); pred = model.predict(((x - mean) / std).astype(np.float32)) + ymean; infer += time.perf_counter() - tick
        acc.add(y, pred, need)
        t0, t1 = weighted_pearson(y[need, 0], pred[need, 0]), weighted_pearson(y[need, 1], pred[need, 1])
        individual.append({"seq_ix": seq, "t0": t0, "t1": t1, "weighted_pearson": (t0 + t1) / 2})
        np.savez_compressed(prediction_dir / f"seq_{seq}.npz", seq_ix=np.int64(seq), step_in_seq=np.arange(WARMUP, 20000), targets=y[need], predictions=pred[need])
    metric = acc.result(); scores = np.asarray([x["weighted_pearson"] for x in individual])
    dump(run / "per_sequence_metrics.json", individual)
    metric.update({"evaluation_kind": "local_need_prediction_all_rows", "role": "fixed_selection_subset", "sequence_count": len(ids), "feature_prepare_seconds": prep, "model_inference_seconds": infer, "feature_prepare_rows_per_second": len(ids) * 20000 / prep, "model_inference_rows_per_second": len(ids) * 20000 / infer, "per_sequence_median": float(np.median(scores)), "per_sequence_iqr": float(np.diff(np.percentile(scores, [25, 75]))[0])})
    return metric


def one(parquet: pq.ParquetFile, index: dict[int, int], train_ids: list[int], select_ids: list[int], dmean: np.ndarray, dstd: np.ndarray, structure: dict[str, dict[str, np.ndarray]], output: Path, variant: str) -> dict[str, object]:
    run = output / "runs" / f"linear_{variant}"
    run.mkdir(parents=True)
    mean, std, ymean, calibration_prep = calibration(parquet, index, train_ids, dmean, dstd, structure, variant)
    model, train_seconds, train_prep, loss = train(parquet, index, train_ids, dmean, dstd, structure, variant, mean, std, ymean)
    torch.save({"state_dict": model.model.state_dict(), "variant": variant, "mean": mean, "std": std, "target_mean": ymean}, run / "model.pt")
    result = evaluate(parquet, index, select_ids, dmean, dstd, structure, variant, model, mean, std, ymean, run)
    result.update({"name": f"linear_{variant}", "model": "linear", "input_width": len(mean), "seed": base.EXPERIMENT_SEED, "train_sequences": len(train_ids), "selection_sequences": len(select_ids), "train_rows": len(train_ids) * len(range(WARMUP, 20000, base.TRAIN_STRIDE)), "train_seconds": train_seconds, "train_feature_prepare_seconds": train_prep, "calibration_feature_prepare_seconds": calibration_prep, "mean_train_batch_mse": loss})
    dump(run / "metrics.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True); parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--index", type=Path, required=True); parser.add_argument("--structure", type=Path, required=True); parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() and any(item.name not in {"process.json", "run.stdout.log", "run.stderr.log"} for item in args.output.iterdir()):
        raise FileExistsError(args.output)
    torch.set_num_threads(1); torch.set_num_interop_threads(1); np.random.seed(base.EXPERIMENT_SEED); random.seed(base.EXPERIMENT_SEED); torch.use_deterministic_algorithms(True, warn_only=True)
    manifest = json.loads(args.manifest.read_text()); frozen_payload = json.loads(args.structure.read_text()); structure = fixed_structure(frozen_payload)
    train_ids, select_ids = manifest["train_ids"], manifest["selection_ids"]
    args.output.mkdir(parents=True, exist_ok=True); dump(args.output / "experiment_manifest.json", {"base_manifest": manifest, "structure_source": str(args.structure), "structure_role": frozen_payload["role"], "frozen_discovery": {name: {key: value.tolist() for key, value in values.items()} for name, values in structure.items()}, "holdout_read": False, "variants": ["raw", "updates", "residual", "graph"]})
    parquet = pq.ParquetFile(args.data); index_payload = json.loads(args.index.read_text()); index = {int(k): int(v) for k, v in index_payload["mapping"].items()}
    dmean, dstd = train_delta_scale(parquet, index, train_ids); np.savez(args.output / "train_delta_standardization.npz", mean=dmean, std=dstd)
    results = [one(parquet, index, train_ids, select_ids, dmean, dstd, structure, args.output, variant) for variant in ("raw", "updates", "residual", "graph")]
    dump(args.output / "comparison.json", results); print(json.dumps([{key: row[key] for key in ("name", "t0", "t1", "weighted_pearson", "input_width", "feature_prepare_seconds", "model_inference_seconds")} for row in results], indent=2))


if __name__ == "__main__": main()
