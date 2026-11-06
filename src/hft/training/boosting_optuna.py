"""Воспроизводимый Optuna-поиск трёх бустеров на фиксированных micro-выборках."""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import sys
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from hft.training.catboost_micro import (
    FEATURE_COLUMNS,
    TARGET_COLUMNS,
    WARMUP,
    FeatureParameters,
    feature_schema,
    transform,
)
from hft.utils import GlobalAccumulator

SEED = 42
TRAIN_ROWS = 1024
VALIDATION_IDS = (
    549075407,
    956250602,
    479977713,
    375825229,
    1637347839,
    60784897,
    1575164747,
    502787044,
    46387172,
    230591109,
    364731346,
    2096970707,
    267888560,
    407004193,
    1847720014,
    1564963512,
    38731050,
    144695344,
    1196188683,
    609398378,
    770574100,
    333430691,
    908929133,
    492789357,
    1942314642,
    172942213,
    791605166,
    1432199446,
    420488849,
    1973284503,
    1690359718,
    1866772618,
)


def _json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )


def _sha(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _steps(rows: int) -> np.ndarray:
    return np.linspace(WARMUP, 20_000 - 1, rows, dtype=np.int32)


def _mapping(data: Path) -> dict[int, int]:
    source = pq.ParquetFile(data)
    if "seq_ix" not in source.schema_arrow.names:
        raise ValueError("data must contain seq_ix")
    result: dict[int, int] = {}
    for row_group in range(source.num_row_groups):
        # В опубликованном train.parquet один row group может пересекать границу
        # batch. Поэтому читается только лёгкая колонка ID, а не предполагается
        # ложное соответствие «row group = sequence».
        values = source.read_row_group(row_group, columns=["seq_ix"], use_threads=False)[
            "seq_ix"
        ].to_numpy()
        for identifier in np.unique(values):
            if int(identifier) in result:
                raise ValueError(f"seq_ix {identifier} разбит между row group")
            result[int(identifier)] = row_group
    return result


def make_split(
    data: Path, baseline_manifest: Path, output: Path, *, train_count: int = 512
) -> dict[str, Any]:
    """Фиксирует три непересекающиеся подмножества из уже допустимого train-prefix."""
    if output.exists():
        return json.loads(output.read_text(encoding="utf-8"))
    baseline = json.loads(baseline_manifest.read_text(encoding="utf-8"))
    allowed = [int(item) for item in baseline["train_prefix_order"]]
    validation = list(VALIDATION_IDS)
    train = [item for item in allowed if item not in set(validation)]
    needed = train_count * 3
    if len(train) < needed:
        raise ValueError(
            f"в исходном train-prefix только {len(train)} разрешённых ID, нужно {needed}"
        )
    groups = {
        f"train_{number}": train[(number - 1) * train_count : number * train_count]
        for number in range(1, 4)
    }
    all_ids = [item for ids in groups.values() for item in ids] + validation
    if len(all_ids) != len(set(all_ids)):
        raise ValueError("обнаружено пересечение train/validation")
    present = _mapping(data)
    missing = sorted(set(all_ids) - set(present))
    if missing:
        raise ValueError(f"ID отсутствуют в data/train.parquet: {missing[:5]}")
    payload = {
        "format_version": 1,
        "seed": SEED,
        "algorithm": (
            "сохранённый train_prefix_order baseline_v1, первые 1536 ID "
            "после исключения validation MICRO 4"
        ),
        "source_baseline_manifest": str(baseline_manifest.resolve()),
        "data": str(data.resolve()),
        "train_rows_per_sequence": TRAIN_ROWS,
        "train_steps": _steps(TRAIN_ROWS).tolist(),
        "validation_post_warmup_rows": 32 * (20_000 - WARMUP),
        "validation_ids": validation,
        **groups,
    }
    payload["sha256"] = _sha(payload)
    _json(output, payload)
    return payload


def _read_sequence(
    source: pq.ParquetFile, row_group: int, expected_seq: int
) -> tuple[int, np.ndarray, np.ndarray]:
    table = source.read_row_group(
        row_group,
        columns=["seq_ix", "step_in_seq", "need_prediction", *FEATURE_COLUMNS, *TARGET_COLUMNS],
        use_threads=False,
    )
    sequence_ids = table["seq_ix"].to_numpy(zero_copy_only=False)
    rows = sequence_ids == expected_seq
    if not np.any(rows):
        raise ValueError(f"seq {expected_seq} не найден в назначенном row group")
    table = table.filter(pa.array(rows))
    seq = int(table["seq_ix"][0].as_py())
    steps = table["step_in_seq"].to_numpy(zero_copy_only=False)
    if not np.array_equal(steps, np.arange(20_000, dtype=steps.dtype)):
        raise ValueError(f"нарушен порядок строк seq {seq}")
    raw = np.column_stack(
        [table[column].to_numpy(zero_copy_only=False) for column in FEATURE_COLUMNS]
    ).astype(np.float32, copy=False)
    target = np.column_stack(
        [table[column].to_numpy(zero_copy_only=False) for column in TARGET_COLUMNS]
    ).astype(np.float32, copy=False)
    return seq, raw, target


def _f2_params() -> FeatureParameters:
    # F2 не использует эти train-only статистики; объект нужен существующему transform.
    return FeatureParameters(
        np.zeros(44, np.float32),
        np.ones(44, np.float32),
        np.zeros(4, np.float32),
        np.ones(4, np.float32),
    )


def _table(seq: int, selected: np.ndarray, raw: np.ndarray, target: np.ndarray) -> pa.Table:
    f2 = transform(raw, "F2", _f2_params())[selected]
    names = feature_schema("F2")
    arrays: dict[str, pa.Array] = {
        "seq_ix": pa.array(np.full(len(selected), seq, np.int32)),
        "step_in_seq": pa.array(selected),
        "t0": pa.array(target[selected, 0]),
        "t1": pa.array(target[selected, 1]),
    }
    arrays.update({name: pa.array(f2[:, index]) for index, name in enumerate(names)})
    return pa.table(arrays)


def prepare_parquet(
    data: Path, split: dict[str, Any], prepared: Path, *, smoke: bool = False
) -> dict[str, str]:
    """Один раз пишет lossless float32 F2-матрицы; история вычисляется до отбора строк."""
    prepared.mkdir(parents=True, exist_ok=True)
    result: dict[str, str] = {}
    source = pq.ParquetFile(data)
    mapping = _mapping(data)
    count = 24 if smoke else 512
    selected_train = _steps(64 if smoke else TRAIN_ROWS)
    validation_ids = split["validation_ids"][:2] if smoke else split["validation_ids"]
    for label in ("train_1", "train_2", "train_3"):
        target = prepared / f"{label}.parquet"
        result[label] = str(target)
        if target.exists():
            continue
        writer: pq.ParquetWriter | None = None
        try:
            for seq in split[label][:count]:
                actual, raw, y = _read_sequence(source, mapping[seq], seq)
                table = _table(actual, selected_train, raw, y)
                if writer is None:
                    writer = pq.ParquetWriter(
                        target,
                        table.schema,
                        compression="zstd",
                        compression_level=3,
                        use_dictionary=False,
                    )
                writer.write_table(table, row_group_size=len(table))
        finally:
            if writer is not None:
                writer.close()
    validation = prepared / "validation.parquet"
    result["validation"] = str(validation)
    if not validation.exists():
        writer = None
        try:
            for seq in validation_ids:
                actual, raw, y = _read_sequence(source, mapping[seq], seq)
                table = _table(actual, np.arange(WARMUP, 20_000, dtype=np.int32), raw, y)
                if writer is None:
                    writer = pq.ParquetWriter(
                        validation,
                        table.schema,
                        compression="zstd",
                        compression_level=3,
                        use_dictionary=False,
                    )
                writer.write_table(table, row_group_size=len(table))
        finally:
            if writer is not None:
                writer.close()
    schemas = [pq.ParquetFile(Path(path)).schema_arrow for path in result.values()]
    if any(schema != schemas[0] for schema in schemas[1:]):
        raise ValueError("схемы подготовленных Parquet не совпадают")
    _json(
        prepared / "prepared_manifest.json",
        {
            "format_version": 1,
            "split_sha256": split["sha256"],
            "files": result,
            "feature_family": "F2: исходные 112 float32 + sequence-local лаги и EMA",
            "feature_count": len(feature_schema("F2")),
            "storage": "Parquet ZSTD без изменения float32 значений; сжатие только транспорта",
            "smoke": smoke,
        },
    )
    return result


def _load(path: Path, columns: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    table = pq.read_table(
        path, columns=["seq_ix", "step_in_seq", "t0", "t1", *columns], use_threads=True
    )
    x = np.column_stack(
        [table[column].to_numpy(zero_copy_only=False) for column in columns]
    ).astype(np.float32, copy=False)
    y = np.column_stack((table["t0"].to_numpy(), table["t1"].to_numpy())).astype(
        np.float32, copy=False
    )
    return x, y, table["seq_ix"].to_numpy(), table["step_in_seq"].to_numpy()


@dataclass
class PCA:
    mean: np.ndarray
    components: np.ndarray

    def apply(self, x: np.ndarray) -> np.ndarray:
        return ((x - self.mean) @ self.components.T).astype(np.float32)

    def save(self, path: Path) -> None:
        np.savez(path, mean=self.mean, components=self.components)


def pca_fit(x: np.ndarray, components: int = 64) -> PCA:
    mean = x.mean(axis=0, dtype=np.float64).astype(np.float32)
    # Корреляционная матрица компактна, а fit использует только данный train-набор.
    centered = x - mean
    covariance = (centered.T @ centered) / max(1, len(x) - 1)
    values, vectors = np.linalg.eigh(covariance.astype(np.float64))
    order = np.argsort(values)[::-1][:components]
    return PCA(mean, vectors[:, order].T.astype(np.float32))


def _score(seq: np.ndarray, step: np.ndarray, y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    accumulator = GlobalAccumulator()
    for identifier in np.unique(seq):
        take = seq == identifier
        full_y = np.zeros((20_000, 2), np.float32)
        full_p = np.zeros((20_000, 2), np.float32)
        mask = np.zeros(20_000, bool)
        full_y[step[take]] = y[take]
        full_p[step[take]] = pred[take]
        mask[step[take]] = True
        accumulator.add(full_y, full_p, mask)
    return accumulator.result()


def _model_params(trial: Any, smoke: bool) -> tuple[str, dict[str, Any], str, bool]:
    backend = trial.suggest_categorical("backend", ["catboost", "xgboost", "lightgbm"])
    family = trial.suggest_categorical("features", ["F0", "F2"])
    pca = trial.suggest_categorical("pca", [False, True])
    trees = trial.suggest_int("trees", 5 if smoke else 120, 20 if smoke else 400)
    common = {
        "trees": trees,
        "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
    }
    if backend == "catboost":
        common |= {
            "depth": trial.suggest_int("depth", 4, 9),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1e-3, 30, log=True),
            "random_strength": trial.suggest_float("random_strength", 0.0, 2.0),
            "rsm": trial.suggest_float("rsm", 0.6, 1.0),
        }
    elif backend == "xgboost":
        common |= {
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "min_child_weight": trial.suggest_float("min_child_weight", 1e-2, 20, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 30, log=True),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 10, log=True),
            "gamma": trial.suggest_float("gamma", 0.0, 5.0),
        }
    else:
        common |= {
            "num_leaves": trial.suggest_int("num_leaves", 8, 128),
            "max_depth": trial.suggest_int("max_depth", -1, 10),
            "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 20, 300),
            "feature_fraction": trial.suggest_float("feature_fraction", 0.6, 1.0),
            "bagging_fraction": trial.suggest_float("bagging_fraction", 0.6, 1.0),
            "bagging_freq": trial.suggest_int("bagging_freq", 1, 8),
            "lambda_l2": trial.suggest_float("lambda_l2", 1e-3, 30, log=True),
            "lambda_l1": trial.suggest_float("lambda_l1", 1e-4, 10, log=True),
        }
    return backend, common, family, pca


def _fit_predict(
    backend: str,
    params: dict[str, Any],
    x: np.ndarray,
    y: np.ndarray,
    valid: np.ndarray,
    directory: Path,
) -> np.ndarray:
    prediction = np.empty((len(valid), 2), np.float32)
    for side, target in enumerate(TARGET_COLUMNS):
        if backend == "catboost":
            from catboost import CatBoostRegressor

            model = CatBoostRegressor(
                loss_function="RMSE",
                iterations=params["trees"],
                learning_rate=params["learning_rate"],
                depth=params["depth"],
                l2_leaf_reg=params["l2_leaf_reg"],
                random_strength=params["random_strength"],
                rsm=params["rsm"],
                random_seed=SEED + side,
                thread_count=4,
                allow_writing_files=False,
                verbose=False,
            )
            model.fit(x, y[:, side])
            prediction[:, side] = model.predict(valid)
            model.save_model(directory / f"model_{target}.cbm")
        elif backend == "xgboost":
            import xgboost as xgb

            config = {key: value for key, value in params.items() if key != "trees"} | {
                "objective": "reg:squarederror",
                "tree_method": "hist",
                "max_bin": 256,
                "nthread": 4,
                "seed": SEED + side,
            }
            model = xgb.train(
                config, xgb.DMatrix(x, label=y[:, side]), num_boost_round=params["trees"]
            )
            prediction[:, side] = model.predict(xgb.DMatrix(valid))
            model.save_model(directory / f"model_{target}.json")
        else:
            import lightgbm as lgb

            config = {key: value for key, value in params.items() if key != "trees"} | {
                "objective": "regression",
                "verbosity": -1,
                "num_threads": 4,
                "seed": SEED + side,
                "feature_pre_filter": False,
            }
            model = lgb.train(
                config,
                lgb.Dataset(x, label=y[:, side], free_raw_data=True),
                num_boost_round=params["trees"],
            )
            prediction[:, side] = model.predict(valid).astype(np.float32)
            model.save_model(str(directory / f"model_{target}.txt"))
    return prediction


def _bundle(directory: Path) -> tuple[int, dict[str, int]]:
    files = sorted(path for path in directory.glob("model_*") if path.is_file())
    raw = {path.name: path.stat().st_size for path in files}
    archive = directory / "models.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as stream:
        for path in files:
            stream.write(path, path.name)
    return archive.stat().st_size, raw


def run_study(root: Path, *, smoke: bool, trials: int) -> None:
    import optuna

    root.mkdir(parents=True, exist_ok=True)
    split = make_split(
        Path(os.environ["HFT_DATA"]),
        Path(os.environ["HFT_BASELINE_MANIFEST"]),
        root / "split_manifest.json",
    )
    files = prepare_parquet(Path(os.environ["HFT_DATA"]), split, root / "prepared", smoke=smoke)
    storage = f"sqlite:///{(root / 'study.sqlite3').resolve().as_posix()}"
    name = "boosting_optuna_smoke_v1" if smoke else "boosting_optuna_main_v1"
    sampler = optuna.samplers.TPESampler(seed=SEED, multivariate=True)
    study = optuna.create_study(
        study_name=name, storage=storage, load_if_exists=True, direction="maximize", sampler=sampler
    )
    _json(
        root / "provenance.json",
        {
            "python": sys.version,
            "platform": platform.platform(),
            "split_sha256": split["sha256"],
            "study_name": name,
            "smoke": smoke,
        },
    )

    def objective(trial: Any) -> float:
        backend, params, family, use_pca = _model_params(trial, smoke)
        columns = feature_schema("F0") if family == "F0" else feature_schema("F2")
        trial_dir = root / "trials" / f"trial_{trial.number:03d}"
        trial_dir.mkdir(parents=True, exist_ok=False)
        valid_x, valid_y, valid_seq, valid_step = _load(Path(files["validation"]), columns)
        records: list[dict[str, Any]] = []
        for index in range(1, 4):
            started = time.perf_counter()
            replica = trial_dir / f"train_{index}"
            replica.mkdir()
            x, y, _, _ = _load(Path(files[f"train_{index}"]), columns)
            x_eval = valid_x
            if use_pca:
                pca = pca_fit(x, min(64, x.shape[1]))
                pca.save(replica / "train_only_pca.npz")
                x = pca.apply(x)
                x_eval = pca.apply(valid_x)
            pred = _fit_predict(backend, params, x, y, x_eval, replica)
            metrics = _score(valid_seq, valid_step, valid_y, pred)
            np.savez_compressed(
                replica / "validation_predictions.npz",
                seq_ix=valid_seq,
                step_in_seq=valid_step,
                targets=valid_y,
                predictions=pred,
            )
            bundle, raw_sizes = _bundle(replica)
            record = {
                "train": index,
                "metrics": metrics,
                "model_bundle_bytes": bundle,
                "raw_model_bytes": raw_sizes,
                "elapsed_seconds": time.perf_counter() - started,
            }
            _json(replica / "result.json", record)
            records.append(record)
            del x, y, pred
        global_values = [item["metrics"]["weighted_pearson"] for item in records]
        average_size = float(np.mean([item["model_bundle_bytes"] for item in records]))
        objective_value = float(
            np.mean(global_values) - 0.003 * math.log2(max(average_size, 1) / (1024 * 1024))
        )
        result = {
            "trial": trial.number,
            "backend": backend,
            "features": family,
            "pca": use_pca,
            "params": params,
            "replicas": records,
            "mean_global_wp": float(np.mean(global_values)),
            "std_global_wp": float(np.std(global_values)),
            "average_model_bundle_bytes": average_size,
            "objective": objective_value,
        }
        _json(trial_dir / "result.json", result)
        trial.set_user_attr("result_path", str((trial_dir / "result.json").resolve()))
        trial.set_user_attr("mean_global_wp", result["mean_global_wp"])
        return objective_value

    if smoke and not study.trials:
        for backend in ("catboost", "xgboost", "lightgbm"):
            for pca in (False, True):
                study.enqueue_trial(
                    {
                        "backend": backend,
                        "features": "F2",
                        "pca": pca,
                        "trees": 10,
                        "learning_rate": 0.08,
                    }
                )
    remaining = max(
        0, trials - len([item for item in study.trials if item.state.name == "COMPLETE"])
    )
    study.optimize(objective, n_trials=remaining, gc_after_trial=True, catch=(MemoryError,))
    completed = [item for item in study.trials if item.state.name == "COMPLETE"]
    _json(
        root / "summary.json",
        {
            "study": name,
            "completed_trials": len(completed),
            "best_trial": study.best_trial.number if completed else None,
            "best_value": study.best_value if completed else None,
            "results": [
                {
                    "number": item.number,
                    "value": item.value,
                    "params": item.params,
                    "attrs": item.user_attrs,
                }
                for item in completed
            ],
        },
    )
