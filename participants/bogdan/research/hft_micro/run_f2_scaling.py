"""Resumable CatBoost GPU F2 scaling experiment (B--E; A is read-only)."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import psutil
import pyarrow.parquet as pq

from hft.utils import TARGET_COLUMNS, WARMUP
from participants.bogdan.research.hft_micro.run_f2_decomposition import artifact_score
from participants.bogdan.research.hft_micro.run_feature_matrix import (
    SEED, SEQUENCE_LENGTH, FeatureParameters, MatrixData, dump_json, feature_schema,
    gpu_memory_mib, read_mapping, read_sequence, run_catboost, stable_order, transform,
)


SCALE = {
    "B": (512, 1024),
    "C": (2048, 256),
    "D": (512, 4096),
    "E": (2048, 1024),
}
BOOTSTRAP_COMPARISONS = (("B", "A"), ("C", "B"), ("D", "B"), ("E", "C"), ("E", "D"))
BOOTSTRAPS = 1000


@dataclass(frozen=True)
class Prepared:
    x_train: np.memmap
    y_train: np.memmap
    x_dev: np.memmap
    y_dev: np.memmap
    dev_seq: np.ndarray
    dev_step: np.ndarray
    train_seconds: float
    dev_seconds: float
    cache_reused: bool


def load_params(path: Path) -> FeatureParameters:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return FeatureParameters(**{name: np.asarray(values, dtype=np.float32) for name, values in raw.items()})


def git_revision(repo: Path) -> str:
    return subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()


def write_memmap(path: Path, shape: tuple[int, ...]) -> np.memmap:
    path.parent.mkdir(parents=True, exist_ok=True)
    return np.memmap(path, mode="w+", dtype=np.float32, shape=shape)


def nested_steps(base_steps: np.ndarray, count: int) -> np.ndarray:
    if count == 4096:
        return base_steps.copy()
    stride = 4096 // count
    selected = base_steps[::stride]
    if len(selected) != count:
        raise ValueError(f"cannot form {count} nested steps from baseline manifest")
    return selected


def select_train_sets(split: dict[str, object], baseline_train: list[int], dev: list[int], independent: list[int]) -> dict[str, list[int]]:
    forbidden = set(dev) | set(independent)
    if forbidden & set(baseline_train):
        raise ValueError("baseline train overlaps excluded dev or independent sequences")
    available = [int(value) for value in split["train"] if int(value) not in forbidden and int(value) not in set(baseline_train)]
    ordered = stable_order(available, "f2-scaling-extra-train")
    train512 = baseline_train + ordered[:512 - len(baseline_train)]
    train2048 = baseline_train + ordered[:2048 - len(baseline_train)]
    if not set(train512).issubset(train2048) or len(set(train2048)) != 2048:
        raise ValueError("nested train-set construction failed")
    return {"B": train512, "C": train2048, "D": train512, "E": train2048}


def build_dev_cache(parquet: pq.ParquetFile, mapping: dict[int, int], dev_ids: list[int], params: FeatureParameters, cache: Path) -> tuple[np.memmap, np.memmap, np.ndarray, np.ndarray, float, bool]:
    rows = len(dev_ids) * (SEQUENCE_LENGTH - WARMUP)
    width = len(feature_schema("F2"))
    metadata = cache / "metadata.json"
    x_path, y_path = cache / "x_dev.f32", cache / "y_dev.f32"
    if metadata.exists() and x_path.exists() and y_path.exists():
        saved = json.loads(metadata.read_text(encoding="utf-8"))
        if saved == {"rows": rows, "width": width, "dev_ids": dev_ids}:
            seq = np.repeat(np.asarray(dev_ids, dtype=np.int32), SEQUENCE_LENGTH - WARMUP)
            step = np.tile(np.arange(WARMUP, SEQUENCE_LENGTH, dtype=np.int32), len(dev_ids))
            return np.memmap(x_path, mode="r", dtype=np.float32, shape=(rows, width)), np.memmap(y_path, mode="r", dtype=np.float32, shape=(rows, 2)), seq, step, 0.0, True
    started = time.perf_counter()
    x, y = write_memmap(x_path, (rows, width)), write_memmap(y_path, (rows, 2))
    offset = 0
    for identifier in dev_ids:
        _, raw, target = read_sequence(parquet, mapping[identifier])
        x[offset:offset + SEQUENCE_LENGTH - WARMUP] = transform(raw, "F2", params)[WARMUP:]
        y[offset:offset + SEQUENCE_LENGTH - WARMUP] = target[WARMUP:]
        offset += SEQUENCE_LENGTH - WARMUP
    x.flush(); y.flush()
    dump_json(metadata, {"rows": rows, "width": width, "dev_ids": dev_ids})
    seq = np.repeat(np.asarray(dev_ids, dtype=np.int32), SEQUENCE_LENGTH - WARMUP)
    step = np.tile(np.arange(WARMUP, SEQUENCE_LENGTH, dtype=np.int32), len(dev_ids))
    return x, y, seq, step, time.perf_counter() - started, False


def build_train_memmap(parquet: pq.ParquetFile, mapping: dict[int, int], ids: list[int], steps: np.ndarray, params: FeatureParameters, prepared: Path) -> tuple[np.memmap, np.memmap, float]:
    rows, width = len(ids) * len(steps), len(feature_schema("F2"))
    x_path, y_path, metadata = prepared / "x_train.f32", prepared / "y_train.f32", prepared / "metadata.json"
    expected = {"rows": rows, "width": width, "sequence_ids": ids, "steps": steps.tolist()}
    if metadata.exists() and x_path.exists() and y_path.exists() and json.loads(metadata.read_text(encoding="utf-8")) == expected:
        return np.memmap(x_path, mode="r", dtype=np.float32, shape=(rows, width)), np.memmap(y_path, mode="r", dtype=np.float32, shape=(rows, 2)), 0.0
    started = time.perf_counter()
    x, y = write_memmap(x_path, (rows, width)), write_memmap(y_path, (rows, 2))
    offset = 0
    for identifier in ids:
        _, raw, target = read_sequence(parquet, mapping[identifier])
        feature = transform(raw, "F2", params)
        x[offset:offset + len(steps)] = feature[steps]
        y[offset:offset + len(steps)] = target[steps]
        offset += len(steps)
    x.flush(); y.flush(); dump_json(metadata, expected)
    return x, y, time.perf_counter() - started


def prepare(parquet: pq.ParquetFile, mapping: dict[int, int], ids: list[int], steps: np.ndarray, dev_ids: list[int], params: FeatureParameters, run_dir: Path, dev_cache: Path) -> Prepared:
    x_dev, y_dev, dev_seq, dev_step, dev_seconds, cache_reused = build_dev_cache(parquet, mapping, dev_ids, params, dev_cache)
    x_train, y_train, train_seconds = build_train_memmap(parquet, mapping, ids, steps, params, run_dir / "prepared")
    return Prepared(x_train, y_train, x_dev, y_dev, dev_seq, dev_step, train_seconds, dev_seconds, cache_reused)


def valid_completed(run_dir: Path) -> bool:
    metrics = run_dir / "metrics.json"
    required = (metrics, run_dir / "model_t0.cbm", run_dir / "model_t1.cbm", run_dir / "dev_predictions.npz")
    if not all(path.exists() for path in required):
        return False
    try:
        saved = json.loads(metrics.read_text(encoding="utf-8"))
        return saved["status"] == "completed" and artifact_score(run_dir / "dev_predictions.npz")[0] == saved["independent_rescore"]
    except (KeyError, OSError, ValueError):
        return False


def execute(run_id: str, run_dir: Path, data: Prepared, params: FeatureParameters, metadata: dict[str, object]) -> dict[str, object]:
    if valid_completed(run_dir):
        return json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    run_dir.mkdir(parents=True, exist_ok=True)
    before_gpu = gpu_memory_mib(); process = psutil.Process(os.getpid())
    matrix = MatrixData(data.x_train, data.y_train, data.x_dev, data.y_dev, data.dev_seq, data.dev_step, params, data.train_seconds + data.dev_seconds)
    result = run_catboost(run_dir, matrix, "F2", feature_schema("F2"))
    rescore, _ = artifact_score(Path(result["prediction_artifact"]))
    result.update({
        "status": "completed", "experiment_id": run_id, "feature_set": "F2", "feature_schema": feature_schema("F2"),
        "feature_count": len(feature_schema("F2")), "train_only_parameters": params.serializable(),
        "independent_rescore": rescore, "resource_usage": {
            "rss_bytes_after": process.memory_info().rss, "gpu_memory_mib_before": before_gpu,
            "gpu_memory_mib_after": gpu_memory_mib(),
        }, **metadata,
    })
    dump_json(run_dir / "metrics.json", result)
    return result


def append_record(output: Path, result: dict[str, object]) -> None:
    record = {"experiment_id": result["experiment_id"], "status": result["status"], "global_wp": result["metrics"]["weighted_pearson"], "metrics_path": str(Path(result["prediction_artifact"]).parent / "metrics.json")}
    with output.joinpath("experiments.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, sort_keys=True) + "\n")


def sequence_moments(arrays: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Sufficient weighted moments per sequence for GlobalAccumulator's metric."""
    sequence_ids = np.unique(arrays["seq_ix"])
    moments = np.empty((len(sequence_ids), 2, 6), dtype=np.float64)
    for index, identifier in enumerate(sequence_ids):
        selected = arrays["seq_ix"] == identifier
        target = np.clip(arrays["targets"][selected], -2.0, 2.0).astype(np.float64)
        prediction = np.clip(arrays["predictions"][selected], -2.0, 2.0).astype(np.float64)
        weight = np.abs(target)
        moments[index, :, 0] = weight.sum(axis=0)
        moments[index, :, 1] = (weight * target).sum(axis=0)
        moments[index, :, 2] = (weight * prediction).sum(axis=0)
        moments[index, :, 3] = (weight * target * target).sum(axis=0)
        moments[index, :, 4] = (weight * prediction * prediction).sum(axis=0)
        moments[index, :, 5] = (weight * target * prediction).sum(axis=0)
    return sequence_ids, moments


def global_wp_from_moments(moments: np.ndarray) -> np.ndarray:
    total, wy, wp, wy2, wp2, wyp = (moments[..., index] for index in range(6))
    mean_y, mean_p = wy / total, wp / total
    variance_y = np.maximum(0.0, wy2 / total - mean_y * mean_y)
    variance_p = np.maximum(0.0, wp2 / total - mean_p * mean_p)
    covariance = wyp / total - mean_y * mean_p
    correlation = np.divide(covariance, np.sqrt(variance_y * variance_p), out=np.zeros_like(covariance), where=(variance_y > 1e-16) & (variance_p > 1e-16))
    return np.clip(correlation, -1.0, 1.0).mean(axis=-1)


def bootstrap_global_difference(baseline: dict[str, np.ndarray], candidate: dict[str, np.ndarray]) -> dict[str, object]:
    if not (np.array_equal(baseline["seq_ix"], candidate["seq_ix"]) and np.array_equal(baseline["step_in_seq"], candidate["step_in_seq"]) and np.array_equal(baseline["targets"], candidate["targets"])):
        raise ValueError("prediction artifacts are not row-aligned")
    sequence_ids, base = sequence_moments(baseline)
    candidate_ids, other = sequence_moments(candidate)
    if not np.array_equal(sequence_ids, candidate_ids):
        raise ValueError("sequence IDs differ between prediction artifacts")
    # This is the exact global-moment form used by GlobalAccumulator, not an
    # average of per-sequence correlations.  Verify it against the official
    # accumulator before resampling sequence clusters.
    base_full = float(global_wp_from_moments(base.sum(axis=0)))
    candidate_full = float(global_wp_from_moments(other.sum(axis=0)))
    base_exact = float(artifact_score_from_arrays(baseline)["weighted_pearson"])
    candidate_exact = float(artifact_score_from_arrays(candidate)["weighted_pearson"])
    if max(abs(base_full - base_exact), abs(candidate_full - candidate_exact)) > 1e-10:
        raise AssertionError("bootstrap moment implementation disagrees with GlobalAccumulator")
    rng = np.random.default_rng(SEED)
    counts = np.empty((BOOTSTRAPS, len(sequence_ids)), dtype=np.int16)
    for repeat in range(BOOTSTRAPS):
        counts[repeat] = np.bincount(rng.choice(len(sequence_ids), size=len(sequence_ids), replace=True), minlength=len(sequence_ids))
    base_scores = global_wp_from_moments(np.einsum("rs,sij->rij", counts, base))
    candidate_scores = global_wp_from_moments(np.einsum("rs,sij->rij", counts, other))
    values = candidate_scores - base_scores
    return {"repeats": BOOTSTRAPS, "method": "GlobalAccumulator-equivalent weighted sufficient moments by resampled seq_ix clusters", "full_set_equivalence_error": {"baseline": abs(base_full - base_exact), "candidate": abs(candidate_full - candidate_exact)}, "mean_delta": float(values.mean()), "ci95": [float(value) for value in np.quantile(values, (.025, .975))], "probability_positive": float(np.mean(values > 0)), "values": values.tolist()}


def artifact_score_from_arrays(arrays: dict[str, np.ndarray]) -> dict[str, object]:
    from participants.bogdan.research.hft_micro.run_feature_matrix import exact_score
    return exact_score(arrays["seq_ix"], arrays["step_in_seq"], arrays["targets"], arrays["predictions"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--matrix", type=Path, required=True)
    parser.add_argument("--independent", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    baseline_manifest = json.loads((args.matrix / "experiment_manifest.json").read_text(encoding="utf-8"))
    split_path, mapping_path = Path(baseline_manifest["split"]), Path(baseline_manifest["mapping"])
    split = json.loads(split_path.read_text(encoding="utf-8")); mapping = read_mapping(mapping_path)
    independent = [int(value) for value in json.loads(args.independent.read_text(encoding="utf-8"))["sequence_ids"]]
    baseline_train = [int(value) for value in baseline_manifest["train_sequence_ids"]]
    dev_ids = [int(value) for value in baseline_manifest["dev_sequence_ids"]]
    base_steps = np.asarray(baseline_manifest["train_steps"], dtype=np.int64)
    if len(baseline_train) != 128 or len(dev_ids) != 32 or len(base_steps) != 4096:
        raise ValueError("feature_matrix_v2 manifest is not the required baseline")
    train_sets = select_train_sets(split, baseline_train, dev_ids, independent)
    params = load_params(args.matrix / "train_only_parameters.json")
    parquet = pq.ParquetFile(baseline_manifest["data"])
    experiment_manifest = {
        "experiment": "hft-micro-f2-scaling-v1", "seed": SEED, "data": baseline_manifest["data"], "split": str(split_path),
        "mapping": str(mapping_path), "baseline_matrix": str(args.matrix), "baseline_run": "hft-micro-feature-matrix-v2-catboost-f2",
        "feature_set": "F2", "feature_count": len(feature_schema("F2")), "dev_sequence_ids": dev_ids,
        "excluded_independent_sequence_ids": independent, "protected_holdout_read": False,
        "preprocessing": "reused train-only parameters from feature_matrix_v2 F2", "code_revision": git_revision(Path.cwd()),
        "runs": {name: {"train_sequence_ids": train_sets[name], "train_rows_per_sequence": rows, "train_steps": nested_steps(base_steps, rows).tolist()} for name, (_, rows) in SCALE.items()},
    }
    dump_json(args.output / "experiment_manifest.json", experiment_manifest)
    dev_cache = args.output / "cache" / "dev_f2"
    outcomes: dict[str, dict[str, object]] = {}
    for name, (sequence_count, row_count) in SCALE.items():
        run_id = f"hft-micro-f2-scaling-v1-{name.lower()}"
        run_dir = args.output / "runs" / run_id
        if valid_completed(run_dir):
            outcomes[name] = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8")); continue
        ids, steps = train_sets[name], nested_steps(base_steps, row_count)
        if len(ids) != sequence_count or len(ids) * len(steps) != sequence_count * row_count:
            raise ValueError(f"sampling contract failed for {name}")
        data = prepare(parquet, mapping, ids, steps, dev_ids, params, run_dir, dev_cache)
        result = execute(run_id, run_dir, data, params, {"seed": SEED, "train_sequence_count": len(ids), "train_rows_per_sequence": len(steps), "train_rows": len(data.x_train), "dev_rows": len(data.x_dev), "preparation": {"train_seconds": data.train_seconds, "dev_seconds": data.dev_seconds, "dev_cache_reused": data.cache_reused}, "sample_steps": steps.tolist(), "sequence_ids": ids})
        outcomes[name] = result; append_record(args.output, result)
        del data

    baseline_path = args.matrix / "runs" / "hft-micro-feature-matrix-v2-catboost-f2" / "dev_predictions.npz"
    arrays, scores = {}, {}
    for name, path in {"A": baseline_path, **{name: Path(value["prediction_artifact"]) for name, value in outcomes.items()}}.items():
        scores[name], arrays[name] = artifact_score(path)
    reference = arrays["A"]
    if not all(np.array_equal(reference[key], candidate[key]) for candidate in arrays.values() for key in ("seq_ix", "step_in_seq", "targets")):
        raise ValueError("dev prediction artifacts are not row-aligned")
    bootstrap = {f"{left}-{right}": bootstrap_global_difference(arrays[right], arrays[left]) for left, right in BOOTSTRAP_COMPARISONS}
    summary = {"baseline": "A", "scores": scores, "bootstrap": bootstrap, "comparisons": ["A/B/C: sequence diversity at fixed 524288 rows", "B/D and C/E: rows at fixed sequence count", "D/E: sequence diversity at fixed 2097152 rows"]}
    dump_json(args.output / "comparison.json", summary)


if __name__ == "__main__":
    main()
