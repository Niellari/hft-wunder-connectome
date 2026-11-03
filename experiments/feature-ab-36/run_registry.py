"""Последовательный возобновляемый runner A_192 + одно семейство реестра.

Каждый completed checkpoint — одна нативная двухвыходная модель. Runner не
трогает точку A и может быть повторно вызван: готовые metrics.json пропускаются.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments" / "f2-multioutput-core"))

from hft.features.feature_ab36 import family_schema, fit as fit_family, transform as transform_family
from hft.training.boosting_optuna import _mapping, _read_sequence, _score
from run_core_retraining import CATBOOST, XGBOOST, subset_transform
from prepared_pipeline import PreparedCache, StageProfiler, dump_json


IMPLEMENTED = ("PIVOT", "LEVEL", "LINES", "BREAK", "SHAPE", "BOCPD", "MSENT", "CROSS", "STACK", "BAND", "RESID", "WAVE", "EVAGE", "EVFLOW", "LEAD", "RECUR", "ACF", "SURPR", "SHIFT", "HAWKS", "ORDENT", "SPREAD", "DEPLET", "DETREND", "R01", "R02", "R03", "E04_CONTROL", "R04", "R05", "R06", "R07", "R08", "R09", "R10", "R11", "R12")


def dump(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")


def read_rows(source: pq.ParquetFile, mapping: dict[int, int], ids: list[int]) -> list[tuple[int, np.ndarray, np.ndarray]]:
    return [_read_sequence(source, mapping[identifier], identifier) for identifier in ids]


def materialize(rows: list[tuple[int, np.ndarray, np.ndarray]], columns: list[str], family: str, params: Any, steps: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x_parts: list[np.ndarray] = []; y_parts: list[np.ndarray] = []; seq_parts: list[np.ndarray] = []; step_parts: list[np.ndarray] = []
    for identifier, raw, target in rows:
        added = transform_family(family, raw, params)
        matrix = np.column_stack((subset_transform(raw, columns), added)).astype(np.float32, copy=False)
        x_parts.append(matrix[steps]); y_parts.append(target[steps]); seq_parts.append(np.full(len(steps), identifier, np.int32)); step_parts.append(steps.astype(np.int32))
    return np.concatenate(x_parts), np.concatenate(y_parts), np.concatenate(seq_parts), np.concatenate(step_parts)


def materialize_ids(source: pq.ParquetFile, mapping: dict[int, int], ids: list[int], columns: list[str], family: str, params: Any, steps: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Ограничивает RAM одной исходной sequence при materialize train."""
    parts = []
    for identifier in ids:
        parts.append(_read_sequence(source, mapping[identifier], identifier))
        # Сразу превращаем маленькую sampled-матрицу и не удерживаем raw всех 512 seq.
        if len(parts) == 16:
            yield_parts = materialize(parts, columns, family, params, steps)
            yield yield_parts
            parts.clear()
    if parts:
        yield materialize(parts, columns, family, params, steps)


def train_one(algorithm: str, x: np.ndarray, y: np.ndarray, vx: np.ndarray, names: list[str], directory: Path) -> tuple[np.ndarray, Path]:
    if algorithm == "catboost":
        from catboost import CatBoostRegressor, Pool
        model = CatBoostRegressor(**CATBOOST, iterations=300, loss_function="MultiRMSE", random_seed=42, thread_count=4, allow_writing_files=False, verbose=False)
        model.fit(Pool(x, label=y, feature_names=names)); prediction = model.predict(vx).astype(np.float32); path = directory / "model_multioutput.cbm"; model.save_model(path)
    else:
        import xgboost as xgb
        model = xgb.train({**XGBOOST, "objective": "reg:squarederror", "multi_strategy": "multi_output_tree", "nthread": 4, "seed": 42}, xgb.DMatrix(x, label=y, feature_names=names), num_boost_round=300)
        prediction = model.predict(xgb.DMatrix(vx, feature_names=names)).astype(np.float32)
        if prediction.ndim != 2 or prediction.shape[1] != 2 or "multi_output_tree" not in model.save_config():
            raise RuntimeError("XGBoost не подтвердил native multi_output_tree")
        path = directory / "model_multioutput.json"; model.save_model(path)
    if prediction.ndim != 2 or prediction.shape[1] != 2: raise RuntimeError("Модель не вернула один прогноз (N,2)")
    return prediction, path


def _xgb_multioutput_split_importance(path: Path, names: list[str]) -> dict[str, float]:
    """Safe native-tree importance for XGBoost multi_output_tree on Windows.

    XGBoost 3.x raises an access violation in ``get_score`` for this model
    layout.  The saved native JSON still records every non-leaf split; split
    counts are deterministic and are the only backend-supported importance
    representation for multi-target trees in this runtime.
    """
    payload = json.loads(path.read_text(encoding="utf-8"))
    trees = payload["learner"]["gradient_booster"]["model"]["trees"]
    counts = np.zeros(len(names), dtype=np.float64)
    for tree in trees:
        for feature, left_child in zip(tree["split_indices"], tree["left_children"], strict=True):
            if left_child != -1:
                counts[int(feature)] += 1.0
    return {name: float(value) for name, value in zip(names, counts, strict=True)}


def _xgb_file_is_multi_output_tree(path: Path) -> bool:
    """Validate persisted vector-leaf trees, independent of transient config."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    trees = payload["learner"]["gradient_booster"]["model"]["trees"]
    targets = payload["learner"]["learner_model_param"].get("num_target")
    return bool(trees) and targets == "2" and all(
        tree["tree_param"].get("size_leaf_vector") == "2" for tree in trees
    )


def _prepared_train_one(
    algorithm: str, x: np.ndarray, y: np.ndarray, vx: np.ndarray, names: list[str], directory: Path
) -> tuple[np.ndarray, Path, dict[str, float], dict[str, float]]:
    """Fit one native multi-output model and measure CPU prediction tail latency."""
    if algorithm == "catboost":
        from catboost import CatBoostRegressor, Pool

        model = CatBoostRegressor(**CATBOOST, iterations=300, loss_function="MultiRMSE", random_seed=42, thread_count=4, allow_writing_files=False, verbose=False)
        model.fit(Pool(x, label=y, feature_names=names))
        prediction = model.predict(vx).astype(np.float32)
        path = directory / "model_multioutput.cbm"; model.save_model(path)
        importance = {name: float(value) for name, value in zip(names, model.get_feature_importance(), strict=True)}
        def predict_slice(begin: int, end: int) -> np.ndarray:
            return model.predict(vx[begin:end])
    else:
        import xgboost as xgb

        path = directory / "model_multioutput.json"
        if path.exists():
            # The failed run saved a valid native model before post-fit
            # importance extraction. Reuse it only if its architecture matches
            # the experiment contract.
            model = xgb.Booster(); model.load_model(path)
            if not _xgb_file_is_multi_output_tree(path):
                archived = directory / "model_invalid_one_output_per_tree.json"
                if not archived.exists():
                    os.replace(path, archived)
                else:
                    path.unlink()
                model = xgb.train({**XGBOOST, "objective": "reg:squarederror", "multi_strategy": "multi_output_tree", "nthread": 4, "seed": 42}, xgb.DMatrix(x, label=y, feature_names=names), num_boost_round=300)
                model.save_model(path)
        else:
            model = xgb.train({**XGBOOST, "objective": "reg:squarederror", "multi_strategy": "multi_output_tree", "nthread": 4, "seed": 42}, xgb.DMatrix(x, label=y, feature_names=names), num_boost_round=300)
            model.save_model(path)
        prediction = model.predict(xgb.DMatrix(vx, feature_names=names)).astype(np.float32)
        if prediction.ndim != 2 or prediction.shape[1] != 2 or not _xgb_file_is_multi_output_tree(path):
            raise RuntimeError("XGBoost не подтвердил native multi_output_tree")
        importance = _xgb_multioutput_split_importance(path, names)
        def predict_slice(begin: int, end: int) -> np.ndarray:
            return model.predict(xgb.DMatrix(vx[begin:end], feature_names=names))
    if prediction.ndim != 2 or prediction.shape[1] != 2:
        raise RuntimeError("Модель не вернула один прогноз (N,2)")
    # The final prediction above is the metric prediction.  This pass measures
    # operational latency in bounded chunks without altering it.
    chunk = 20_000; timings: list[float] = []
    for begin in range(0, len(vx), chunk):
        started = time.perf_counter(); predict_slice(begin, min(begin + chunk, len(vx))); timings.append(time.perf_counter() - started)
    timing = np.asarray(timings, dtype=np.float64)
    latency = {
        "chunk_rows": chunk,
        "chunks": int(len(timing)),
        "p50_seconds": float(np.quantile(timing, .50)),
        "p95_seconds": float(np.quantile(timing, .95)),
        "max_seconds": float(np.max(timing)),
        "rows_per_second": float(len(vx) / np.sum(timing)),
    }
    return prediction, path, importance, latency


def _process_state(path: Path, family: str, status: str, **extra: Any) -> None:
    dump(path, {"status": status, "pid": os.getpid(), "family": family, "runner": str(Path(__file__).resolve()), "updated_unix": time.time(), **extra})


def _run_prepared(args: Any, manifest: dict[str, Any], split: dict[str, Any], columns: list[str]) -> None:
    """Bounded-memory exact canonical-v1 execution for the two unfinished engines."""
    root = args.output / args.family; root.mkdir(parents=True, exist_ok=True)
    dump(root / "family_contract.json", {
        "family": args.family, "base": "A_192_tie_aware", "base_columns": columns,
        "architecture": {"catboost": "MultiRMSE", "xgboost": "multi_output_tree"},
        "split_sha256": split["sha256"], "train_only_parameter_rows": "complete train-only sequences; exact disk-backed calibration",
        "feature_generation": "complete causal sequence before sampled-row extraction",
        "pipeline": "bounded_memmap_numba", "status": "running",
    })
    profiler = StageProfiler(root / "stage_profile.json")
    _process_state(args.output / "process.json", args.family, "running_prepared", pipeline="bounded_memmap_numba")
    with profiler.stage("parquet_open_and_mapping", family=args.family):
        source = pq.ParquetFile(args.data); mapping = _mapping(args.data)
    cache = PreparedCache(
        args.output / "prepared_cache_v2", source, mapping, args.data, columns,
        split["sha256"], manifest.get("candidate", {}).get("schema_sha256", "unknown"), profiler,
    )
    validation_ids = [int(value) for value in split["validation_ids"]]
    validation_steps = np.arange(99, 20_000, dtype=np.int64)
    validation_base = cache.prepare_base("validation", validation_ids, validation_steps)
    _, vy, vs, vt = validation_base.arrays()
    records: list[dict[str, Any]] = []
    for replica in (1, 2, 3):
        train_ids = [int(value) for value in split[f"train_{replica}"]]
        train_steps = np.asarray(split["train_steps"], dtype=np.int64)
        _process_state(args.output / "process.json", args.family, "running_prepared", replica=replica, stage="prepare_train_base")
        train_base = cache.prepare_base(f"train_{replica}", train_ids, train_steps)
        with profiler.stage("fit_train_only_parameters", family=args.family, replica=replica, sequences=len(train_ids)):
            params, parameters_hash = cache.fit_params(args.family, train_ids, replica)
        names = columns + family_schema(args.family, params)
        _process_state(args.output / "process.json", args.family, "running_prepared", replica=replica, stage="prepare_train_features")
        prepared_train = cache.prepare_family(args.family, f"train_{replica}", train_ids, train_steps, train_base, params, parameters_hash)
        prepared_validation = cache.prepare_family(args.family, "validation", validation_ids, validation_steps, validation_base, params, parameters_hash)
        x, y, _, _ = train_base.arrays(); x = prepared_train.array()
        vx = prepared_validation.array()
        for algorithm in ("catboost", "xgboost"):
            directory = root / f"{algorithm}_train_{replica}"; metrics_path = directory / "metrics.json"
            if metrics_path.exists() and (directory / "validation_predictions.npz").exists():
                records.append(json.loads(metrics_path.read_text(encoding="utf-8"))); continue
            directory.mkdir(parents=True, exist_ok=True)
            _process_state(args.output / "process.json", args.family, "running_prepared", replica=replica, algorithm=algorithm, stage="training")
            before = psutil.Process().memory_info().rss; started = time.perf_counter()
            with profiler.stage("model_training", family=args.family, replica=replica, algorithm=algorithm, rows=len(x), columns=len(names)):
                prediction, model_path, importance, latency = _prepared_train_one(algorithm, x, y, vx, names, directory)
            metrics = _score(vs, vt, vy, prediction)
            with profiler.stage("artifact_save", family=args.family, replica=replica, algorithm=algorithm):
                np.savez_compressed(directory / "validation_predictions.npz", seq_ix=vs, step_in_seq=vt, targets=vy, predictions=prediction, feature_names=np.asarray(names))
                dump(directory / "feature_importance.json", {"family": args.family, "algorithm": algorithm, "method": "native_prediction_values" if algorithm == "catboost" else "native_multioutput_split_count", "importance": importance})
            with np.load(directory / "validation_predictions.npz") as saved:
                check = _score(saved["seq_ix"], saved["step_in_seq"], saved["targets"], saved["predictions"])
            if abs(check["weighted_pearson"] - metrics["weighted_pearson"]) > 1e-12:
                raise RuntimeError("Независимый WP-rescore не совпал")
            record = {
                "status": "completed_verified", "family": args.family, "algorithm": algorithm, "train_replica": replica,
                "architecture": "MultiRMSE" if algorithm == "catboost" else "multi_output_tree", "feature_count": len(names),
                "feature_names": names, "metrics": metrics, "independent_rescore": check, "seconds": time.perf_counter()-started,
                "rss_delta_bytes": psutil.Process().memory_info().rss-before, "model": str(model_path), "model_bytes": model_path.stat().st_size,
                "prediction_shape": list(prediction.shape), "cpu_inference": latency, "parameters_sha256": parameters_hash,
                "prepared_train_manifest": prepared_train.manifest, "prepared_validation_manifest": prepared_validation.manifest,
            }
            dump(metrics_path, record); records.append(record)
            print(f"[{args.family}] replica={replica}: checkpoint {algorithm} complete", flush=True)
        del x, y, vx
    dump(root / "summary.json", {"status": "completed_verified", "family": args.family, "records": records, "pipeline": "bounded_memmap_numba"})
    dump(args.output / "registry_status.json", {"status": "family_completed", "current_family": args.family, "implemented_families": IMPLEMENTED, "completed_records": len(records)})
    _process_state(args.output / "process.json", args.family, "completed", completed_records=len(records))


def main() -> None:
    parser = argparse.ArgumentParser(); parser.add_argument("--family", choices=IMPLEMENTED, required=True); parser.add_argument("--data", type=Path, required=True); parser.add_argument("--split", type=Path, required=True); parser.add_argument("--a-manifest", type=Path, required=True); parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(); manifest = json.loads(args.a_manifest.read_text(encoding="utf-8")); split = json.loads(args.split.read_text(encoding="utf-8")); columns = manifest["candidate"]["ordered_columns"]
    if manifest["status"] != "frozen_verified" or len(columns) != 192: raise ValueError("A_192 не зафиксирована")
    # BOCPD/MSENT are the only unfinished canonical families.  Their preparation
    # intentionally bypasses the legacy list/concatenate materializer.
    if args.family in {"BOCPD", "MSENT"}:
        try:
            _run_prepared(args, manifest, split, columns)
        except BaseException as error:
            _process_state(args.output / "process.json", args.family, "failed", error_type=type(error).__name__, error=str(error), traceback=traceback.format_exc())
            raise
        return
    root = args.output / args.family; root.mkdir(parents=True, exist_ok=True); dump(root / "family_contract.json", {"family": args.family, "base": "A_192_tie_aware", "base_columns": columns, "architecture": {"catboost": "MultiRMSE", "xgboost": "multi_output_tree"}, "split_sha256": split["sha256"], "train_only_parameter_rows": "те же 512×1024 sampled rows, что у A; transform использует полную историю sequence", "status": "running"})
    dump(args.output / "process.json", {"status": "running", "pid": os.getpid(), "family": args.family, "started_unix": time.time(), "runner": str(Path(__file__).resolve())})
    dump(args.output / "registry_status.json", {"status": "running", "current_family": args.family, "implemented_families": IMPLEMENTED})
    print(f"[{args.family}] opening parquet", flush=True)
    source = pq.ParquetFile(args.data); mapping = _mapping(args.data)
    print(f"[{args.family}] reading validation sequences", flush=True)
    validation = read_rows(source, mapping, [int(value) for value in split["validation_ids"]]); validation_steps = np.arange(99, 20_000, dtype=np.int64)
    process = psutil.Process(); records = []
    for replica in (1, 2, 3):
        train_ids = [int(value) for value in split[f"train_{replica}"]]; sampled_steps = np.asarray(split["train_steps"], dtype=np.int64)
        # A обучалась ровно на этих 1024 строках каждой sequence. Параметры B
        # оцениваются на том же train-only наборе; полная история всё равно
        # используется ниже для причинного transform каждой sequence.
        print(f"[{args.family}] replica={replica}: reading train-only parameter rows", flush=True)
        # canonical-v1 calibration is defined on complete train-only sequences;
        # historical families retain their originally sampled calibration path.
        canonical = args.family in {"PIVOT", "LEVEL", "LINES", "BREAK", "SHAPE", "BOCPD", "MSENT"}
        param_rows = [_read_sequence(source, mapping[identifier], identifier)[1][(slice(None) if canonical else sampled_steps)] for identifier in train_ids]
        print(f"[{args.family}] replica={replica}: fitting train-only parameters", flush=True)
        params = fit_family(args.family, param_rows); del param_rows
        names = columns + family_schema(args.family, params)
        print(f"[{args.family}] replica={replica}: materializing train ({len(names)} columns)", flush=True)
        packed = list(materialize_ids(source, mapping, train_ids, columns, args.family, params, sampled_steps))
        x = np.concatenate([item[0] for item in packed]); y = np.concatenate([item[1] for item in packed]); del packed
        print(f"[{args.family}] replica={replica}: materializing validation", flush=True)
        vx, vy, vs, vt = materialize(validation, columns, args.family, params, validation_steps)
        for algorithm in ("catboost", "xgboost"):
            directory = root / f"{algorithm}_train_{replica}"; metrics_path = directory / "metrics.json"
            if metrics_path.exists() and (directory / "validation_predictions.npz").exists(): records.append(json.loads(metrics_path.read_text(encoding="utf-8"))); continue
            directory.mkdir(parents=True, exist_ok=True); started = time.perf_counter(); before = process.memory_info().rss
            print(f"[{args.family}] replica={replica}: training {algorithm}", flush=True)
            prediction, model_path = train_one(algorithm, x, y, vx, names, directory); metrics = _score(vs, vt, vy, prediction)
            np.savez_compressed(directory / "validation_predictions.npz", seq_ix=vs, step_in_seq=vt, targets=vy, predictions=prediction, feature_names=np.asarray(names))
            with np.load(directory / "validation_predictions.npz") as saved: check = _score(saved["seq_ix"], saved["step_in_seq"], saved["targets"], saved["predictions"])
            if abs(check["weighted_pearson"] - metrics["weighted_pearson"]) > 1e-12: raise RuntimeError("Независимый WP-rescore не совпал")
            record = {"status": "completed_verified", "family": args.family, "algorithm": algorithm, "train_replica": replica, "architecture": "MultiRMSE" if algorithm == "catboost" else "multi_output_tree", "feature_count": len(names), "feature_names": names, "metrics": metrics, "independent_rescore": check, "seconds": time.perf_counter() - started, "rss_delta_bytes": process.memory_info().rss - before, "model": str(model_path), "model_bytes": model_path.stat().st_size, "prediction_shape": list(prediction.shape)}
            dump(metrics_path, record); records.append(record)
            print(f"[{args.family}] replica={replica}: checkpoint {algorithm} complete", flush=True)
        del x, y
    dump(root / "summary.json", {"status": "completed_verified", "family": args.family, "records": records})
    dump(args.output / "registry_status.json", {"status": "family_completed", "current_family": args.family, "implemented_families": IMPLEMENTED, "completed_records": len(records)})
    dump(args.output / "process.json", {"status": "completed", "pid": os.getpid(), "family": args.family, "finished_unix": time.time()})


if __name__ == "__main__": main()
