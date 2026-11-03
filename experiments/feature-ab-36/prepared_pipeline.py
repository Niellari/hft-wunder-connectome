"""Bounded-memory preparation and profiling for canonical-v1 AB-36 runs."""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import psutil
import pyarrow.parquet as pq

from hft.features.feature_ab36 import PRICE_GROUPS, family_schema
from hft.features.feature_ab36_canonical import (
    BOCPDParams,
    ExtremumParams,
    MSentParams,
    price_aggregates,
    transform_bocpd_batch,
    transform_msent_batch,
)
from hft.training.boosting_optuna import _read_sequence
from run_core_retraining import subset_transform

# Windows paths can be limited to 260 characters in the active Python runtime.
# Short deterministic directory tokens retain identity in manifests while keeping
# memmap file names valid.
CACHE_VERSION = "canonical-v1-prepared-v3"
COMPILED_FAMILIES = {"BOCPD", "MSENT"}


def stable_hash(value: Any) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def file_hash(path: Path, block_size: int = 8 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(block_size):
            digest.update(block)
    return digest.hexdigest()


def dump_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(temporary, path)


class StageProfiler:
    def __init__(self, path: Path):
        self.path = path
        self.process = psutil.Process()
        self.records: list[dict[str, Any]] = []

    def _io(self) -> tuple[int, int]:
        try:
            counters = self.process.io_counters()
            return int(counters.read_bytes), int(counters.write_bytes)
        except (psutil.Error, AttributeError):
            return 0, 0

    @contextmanager
    def stage(self, name: str, **metadata: Any) -> Iterator[None]:
        stop = threading.Event()
        peak = [self.process.memory_info().rss]

        def sample() -> None:
            while not stop.wait(0.05):
                try:
                    peak[0] = max(peak[0], self.process.memory_info().rss)
                except psutil.Error:
                    return

        sampler = threading.Thread(target=sample, name=f"rss-{name}", daemon=True)
        sampler.start()
        started = time.perf_counter()
        cpu_started = sum(self.process.cpu_times()[:2])
        read_started, write_started = self._io()
        status = "completed"
        try:
            yield
        except BaseException:
            status = "failed"
            raise
        finally:
            stop.set()
            sampler.join(timeout=1.0)
            peak[0] = max(peak[0], self.process.memory_info().rss)
            read_finished, write_finished = self._io()
            record = {
                "name": name,
                "status": status,
                "wall_seconds": time.perf_counter() - started,
                "cpu_seconds": sum(self.process.cpu_times()[:2]) - cpu_started,
                "peak_rss_bytes": peak[0],
                "io_read_bytes": max(0, read_finished - read_started),
                "io_write_bytes": max(0, write_finished - write_started),
                **metadata,
            }
            self.records.append(record)
            dump_json(self.path, {"cache_version": CACHE_VERSION, "stages": self.records})

    def add(self, name: str, wall_seconds: float, **metadata: Any) -> None:
        self.records.append({"name": name, "status": "completed", "wall_seconds": wall_seconds, **metadata})
        dump_json(self.path, {"cache_version": CACHE_VERSION, "stages": self.records})


@dataclass(frozen=True)
class PreparedBase:
    directory: Path
    x_path: Path
    y_path: Path
    seq_path: Path
    step_path: Path
    manifest: dict[str, Any]

    def arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        return (
            np.load(self.x_path, mmap_mode="r"),
            np.load(self.y_path, mmap_mode="r"),
            np.load(self.seq_path, mmap_mode="r"),
            np.load(self.step_path, mmap_mode="r"),
        )


@dataclass(frozen=True)
class PreparedFamily:
    x_path: Path
    manifest: dict[str, Any]

    def array(self) -> np.ndarray:
        return np.load(self.x_path, mmap_mode="r")


class PreparedCache:
    def __init__(
        self,
        root: Path,
        source: pq.ParquetFile,
        mapping: dict[int, int],
        data_path: Path,
        columns: list[str],
        split_sha256: str,
        a_schema_sha256: str,
        profiler: StageProfiler,
    ):
        self.root = root
        self.source = source
        self.mapping = mapping
        self.data_path = data_path
        self.columns = columns
        self.profiler = profiler
        stat = data_path.stat()
        self.data_signature = {
            "path": str(data_path.resolve()),
            "bytes": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
        }
        self.schema_hash = stable_hash(
            {
                "version": CACHE_VERSION,
                "columns": columns,
                "price_groups": [group.tolist() for group in PRICE_GROUPS],
                "split_sha256": split_sha256,
                "a_schema_sha256": a_schema_sha256,
                "data": self.data_signature,
            }
        )
        self.aggregate_root = root / "aggregates" / self.schema_hash[:16]
        self.base_root = root / "base" / self.schema_hash[:16]

    def aggregate_path(self, identifier: int) -> Path:
        return self.aggregate_root / f"{identifier}.npy"

    def _write_aggregate(self, identifier: int, raw: np.ndarray) -> dict[str, Any]:
        path = self.aggregate_path(identifier)
        manifest_path = path.with_suffix(".json")
        expected = {
            "cache_version": CACHE_VERSION,
            "schema_hash": self.schema_hash,
            "identifier": identifier,
            "shape": [len(raw), 4],
            "dtype": "float64",
        }
        if path.exists() and manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if all(manifest.get(key) == value for key, value in expected.items()):
                return manifest
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, price_aggregates(raw, PRICE_GROUPS).astype(np.float64, copy=False))
        manifest = {**expected, "sha256": file_hash(path), "bytes": path.stat().st_size}
        dump_json(manifest_path, manifest)
        return manifest

    def prepare_base(
        self, name: str, identifiers: list[int], steps: np.ndarray
    ) -> PreparedBase:
        steps = np.asarray(steps, dtype=np.int64)
        identity = {
            "cache_version": CACHE_VERSION,
            "schema_hash": self.schema_hash,
            "name": name,
            "ids_hash": stable_hash(identifiers),
            "steps_hash": hashlib.sha256(steps.tobytes()).hexdigest(),
            "sequence_count": len(identifiers),
            "rows_per_sequence": len(steps),
        }
        key = stable_hash(identity)[:24]
        directory = self.base_root / key
        manifest_path = directory / "manifest.json"
        paths = {
            "x": directory / "x.npy",
            "y": directory / "y.npy",
            "seq": directory / "seq.npy",
            "step": directory / "step.npy",
        }
        if manifest_path.exists() and all(path.exists() for path in paths.values()):
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if all(manifest.get(k) == v for k, v in identity.items()):
                return PreparedBase(directory, paths["x"], paths["y"], paths["seq"], paths["step"], manifest)
        directory.mkdir(parents=True, exist_ok=True)
        rows = len(identifiers) * len(steps)
        x = np.lib.format.open_memmap(paths["x"], mode="w+", dtype=np.float32, shape=(rows, len(self.columns)))
        y = np.lib.format.open_memmap(paths["y"], mode="w+", dtype=np.float32, shape=(rows, 2))
        seq = np.lib.format.open_memmap(paths["seq"], mode="w+", dtype=np.int32, shape=(rows,))
        step = np.lib.format.open_memmap(paths["step"], mode="w+", dtype=np.int32, shape=(rows,))
        read_seconds = 0.0
        aggregate_seconds = 0.0
        base_transform_seconds = 0.0
        extraction_seconds = 0.0
        for index, identifier in enumerate(identifiers):
            started = time.perf_counter()
            _, raw, target = _read_sequence(self.source, self.mapping[identifier], identifier)
            read_seconds += time.perf_counter() - started
            started = time.perf_counter()
            self._write_aggregate(identifier, raw)
            aggregate_seconds += time.perf_counter() - started
            destination = slice(index * len(steps), (index + 1) * len(steps))
            started = time.perf_counter()
            full_base = subset_transform(raw, self.columns)
            base_transform_seconds += time.perf_counter() - started
            started = time.perf_counter()
            x[destination] = full_base[steps]
            y[destination] = target[steps]
            seq[destination] = identifier
            step[destination] = steps
            extraction_seconds += time.perf_counter() - started
        for array in (x, y, seq, step):
            array.flush()
        del x, y, seq, step
        files = {
            name: {"sha256": file_hash(path), "bytes": path.stat().st_size}
            for name, path in paths.items()
        }
        manifest = {**identity, "files": files, "parquet_passes": 1}
        dump_json(manifest_path, manifest)
        common = {"cache": name, "sequences": len(identifiers), "rows_per_sequence": len(steps)}
        self.profiler.add("parquet_read", read_seconds, **common, sequence_passes=1)
        self.profiler.add("aggregate_cache", aggregate_seconds, **common, sequence_passes=1)
        self.profiler.add("base_feature_generation", base_transform_seconds, **common, sequence_passes=1)
        self.profiler.add("sampled_row_extraction", extraction_seconds, **common, sequence_passes=1)
        return PreparedBase(directory, paths["x"], paths["y"], paths["seq"], paths["step"], manifest)

    def load_aggregate_batch(self, identifiers: list[int]) -> np.ndarray:
        arrays = [np.load(self.aggregate_path(identifier), mmap_mode="r") for identifier in identifiers]
        return np.stack(arrays).astype(np.float64, copy=False)

    def _changes_cache(self, identifiers: list[int], replica_hash: str) -> tuple[Path, int]:
        directory = self.root / "calibration" / replica_hash
        path = directory / "changes.npy"
        manifest_path = directory / "changes.json"
        lengths = [np.load(self.aggregate_path(identifier), mmap_mode="r").shape[0] - 1 for identifier in identifiers]
        rows = sum(lengths)
        identity = {
            "cache_version": CACHE_VERSION,
            "schema_hash": self.schema_hash,
            "replica_hash": replica_hash,
            "shape": [rows, 4],
            "dtype": "float64",
        }
        if path.exists() and manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if all(manifest.get(k) == v for k, v in identity.items()):
                return path, rows
        directory.mkdir(parents=True, exist_ok=True)
        changes = np.lib.format.open_memmap(path, mode="w+", dtype=np.float64, shape=(rows, 4))
        offset = 0
        for identifier, length in zip(identifiers, lengths, strict=True):
            aggregate = np.load(self.aggregate_path(identifier), mmap_mode="r")
            changes[offset : offset + length] = np.diff(aggregate, axis=0)
            offset += length
        changes.flush()
        del changes
        dump_json(manifest_path, {**identity, "sha256": file_hash(path), "bytes": path.stat().st_size})
        return path, rows

    def fit_params(self, family: str, identifiers: list[int], replica: int) -> tuple[Any, str]:
        replica_hash = stable_hash(
            {"schema_hash": self.schema_hash, "replica": replica, "identifiers": identifiers}
        )
        directory = self.root / "calibration" / replica_hash
        params_path = directory / f"{family.lower()}_params.json"
        if params_path.exists():
            saved = json.loads(params_path.read_text(encoding="utf-8"))
            if saved.get("replica_hash") == replica_hash and saved.get("family") == family:
                return self._restore_params(family, saved["parameters"]), saved["parameters_sha256"]
        if family in {"PIVOT", "LEVEL", "LINES", "BREAK", "SHAPE", "BOCPD"}:
            changes_path, _ = self._changes_cache(identifiers, replica_hash)
            changes = np.load(changes_path, mmap_mode="r")
        if family in {"PIVOT", "LEVEL", "LINES", "BREAK", "SHAPE"}:
            floor = np.empty(4, dtype=np.float64)
            for group in range(4):
                absolute = np.abs(np.asarray(changes[:, group]))
                positive = absolute[absolute > 0]
                floor[group] = max(EPS, 0.01 * np.median(positive)) if len(positive) else EPS
            params: Any = ExtremumParams(floor)
        elif family == "BOCPD":
            median = np.empty(4, dtype=np.float64)
            spread = np.empty(4, dtype=np.float64)
            for group in range(4):
                column = np.asarray(changes[:, group])
                center = np.median(column)
                q25, q75 = np.quantile(column, [0.25, 0.75])
                absolute = np.abs(column - center)
                mad = np.median(absolute)
                nonzero = absolute[absolute > 0]
                fallback = np.median(nonzero) if len(nonzero) else 0.0
                median[group] = center
                spread[group] = max((q75 - q25) / 1.349, mad * 1.4826, fallback, EPS)
            params = BOCPDParams(median, spread)
        elif family == "MSENT":
            count = 0
            total = np.zeros(4, dtype=np.float64)
            for identifier in identifiers:
                aggregate = np.load(self.aggregate_path(identifier), mmap_mode="r")
                total += aggregate.sum(axis=0, dtype=np.float64)
                count += len(aggregate)
            mean = total / count
            squared = np.zeros(4, dtype=np.float64)
            for identifier in identifiers:
                aggregate = np.load(self.aggregate_path(identifier), mmap_mode="r")
                delta = aggregate - mean
                squared += np.sum(delta * delta, axis=0, dtype=np.float64)
            params = MSentParams(np.maximum(np.sqrt(squared / count), EPS))
        else:
            raise KeyError(f"unsupported prepared family {family}")
        serializable = params.serializable()
        parameters_hash = stable_hash(serializable)
        dump_json(
            params_path,
            {
                "cache_version": CACHE_VERSION,
                "family": family,
                "replica": replica,
                "replica_hash": replica_hash,
                "parameters": serializable,
                "parameters_sha256": parameters_hash,
                "complete_train_only_sequences": len(identifiers),
            },
        )
        return params, parameters_hash

    @staticmethod
    def _restore_params(family: str, value: dict[str, Any]) -> Any:
        if family == "BOCPD":
            return BOCPDParams(np.asarray(value["median"]), np.asarray(value["scale"]))
        if family == "MSENT":
            return MSentParams(np.asarray(value["sigma"]))
        return ExtremumParams(np.asarray(value["floor"]))

    def prepare_family(
        self,
        family: str,
        name: str,
        identifiers: list[int],
        steps: np.ndarray,
        base: PreparedBase,
        params: Any,
        parameters_hash: str,
        batch_size: int = 16,
    ) -> PreparedFamily:
        if family not in COMPILED_FAMILIES:
            raise KeyError(f"prepared batch transform is unavailable for {family}")
        schema = family_schema(family, params)
        identity = {
            "cache_version": CACHE_VERSION,
            "family": family,
            "name": name,
            "base_manifest_hash": stable_hash(base.manifest),
            "parameters_sha256": parameters_hash,
            "feature_schema_hash": stable_hash(schema),
            "batch_size": batch_size,
        }
        directory = self.root / "family" / family / stable_hash(identity)
        feature_path = directory / "features.npy"
        x_path = directory / "x.npy"
        manifest_path = directory / "manifest.json"
        if feature_path.exists() and x_path.exists() and manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if all(manifest.get(k) == v for k, v in identity.items()):
                return PreparedFamily(x_path, manifest)
        directory.mkdir(parents=True, exist_ok=True)
        rows = len(identifiers) * len(steps)
        with self.profiler.stage(
            "family_feature_generation",
            family=family,
            cache=name,
            sequences=len(identifiers),
            full_rows_per_sequence=int(np.max(steps)) + 1,
            aggregate_passes=1,
            batch_size=batch_size,
        ):
            features = np.lib.format.open_memmap(
                feature_path, mode="w+", dtype=np.float32, shape=(rows, len(schema))
            )
            transform = transform_bocpd_batch if family == "BOCPD" else transform_msent_batch
            for begin in range(0, len(identifiers), batch_size):
                batch_ids = identifiers[begin : begin + batch_size]
                aggregate = self.load_aggregate_batch(batch_ids)
                generated = transform(aggregate, params, steps)
                destination = slice(begin * len(steps), (begin + len(batch_ids)) * len(steps))
                features[destination] = generated.reshape(-1, len(schema))
            features.flush()
            del features
        with self.profiler.stage(
            "matrix_assembly",
            family=family,
            cache=name,
            rows=rows,
            columns=len(self.columns) + len(schema),
            matrix_passes=1,
        ):
            base_x = np.load(base.x_path, mmap_mode="r")
            feature_x = np.load(feature_path, mmap_mode="r")
            x = np.lib.format.open_memmap(
                x_path,
                mode="w+",
                dtype=np.float32,
                shape=(rows, len(self.columns) + len(schema)),
            )
            copy_block = 65_536
            for begin in range(0, rows, copy_block):
                end = min(rows, begin + copy_block)
                x[begin:end, : len(self.columns)] = base_x[begin:end]
                x[begin:end, len(self.columns) :] = feature_x[begin:end]
            x.flush()
            del x, base_x, feature_x
        manifest = {
            **identity,
            "rows": rows,
            "columns": len(self.columns) + len(schema),
            "feature_names": self.columns + schema,
            "feature_file": {"sha256": file_hash(feature_path), "bytes": feature_path.stat().st_size},
            "x_file": {"sha256": file_hash(x_path), "bytes": x_path.stat().st_size},
            "aggregate_passes": 1,
            "matrix_assembly_passes": 1,
        }
        dump_json(manifest_path, manifest)
        return PreparedFamily(x_path, manifest)


EPS = 1e-6
