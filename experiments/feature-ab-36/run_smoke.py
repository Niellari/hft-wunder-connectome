"""Сквозной smoke двух семейств реестра без изменения научной очереди.

Это реальный путь raw sequence -> A-192 + family -> native multioutput model
-> predictions (N,2) -> exact scorer. Объём намеренно уменьшен и результаты
не смешиваются с будущими полными B-экспериментами.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from hft.features.feature_ab36 import family_schema, fit, transform
from hft.training.boosting_optuna import _mapping, _read_sequence, _score

sys.path.insert(0, str(ROOT / "experiments" / "f2-multioutput-core"))
from run_core_retraining import subset_transform


def dump(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")


def train(algorithm: str, x: np.ndarray, y: np.ndarray, vx: np.ndarray) -> np.ndarray:
    if algorithm == "catboost":
        from catboost import CatBoostRegressor
        model = CatBoostRegressor(iterations=12, depth=4, learning_rate=0.16, loss_function="MultiRMSE", random_seed=42, thread_count=4, allow_writing_files=False, verbose=False)
        model.fit(x, y)
        return model.predict(vx).astype(np.float32)
    import xgboost as xgb
    model = xgb.train({"objective": "reg:squarederror", "multi_strategy": "multi_output_tree", "max_depth": 5, "tree_method": "hist", "max_bin": 256, "nthread": 4, "seed": 42}, xgb.DMatrix(x, label=y), num_boost_round=12)
    prediction = model.predict(xgb.DMatrix(vx)).astype(np.float32)
    if prediction.ndim != 2 or prediction.shape[1] != 2 or "multi_output_tree" not in model.save_config():
        raise RuntimeError("Smoke не получил нативный XGBoost multi_output_tree")
    return prediction


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(); parser.add_argument("--data", type=Path, required=True); parser.add_argument("--split", type=Path, required=True); parser.add_argument("--a-manifest", type=Path, required=True); parser.add_argument("--output", type=Path, required=True); parser.add_argument("--families", nargs="+", default=("CROSS", "R01"))
    args = parser.parse_args()
    split = json.loads(args.split.read_text(encoding="utf-8")); point_a = json.loads(args.a_manifest.read_text(encoding="utf-8")); columns = point_a["candidate"]["ordered_columns"]
    parquet = pq.ParquetFile(args.data); mapping = _mapping(args.data)
    train_id = int(split["train_1"][0]); validation_id = int(split["validation_ids"][0]); steps = np.asarray(split["train_steps"], dtype=np.int64)
    _, train_raw, train_y = _read_sequence(parquet, mapping[train_id], train_id); _, valid_raw, valid_y = _read_sequence(parquet, mapping[validation_id], validation_id)
    rows: list[dict[str, object]] = []
    for family in args.families:
        params = fit(family, [train_raw])
        names = columns + family_schema(family, params)
        x = np.column_stack((subset_transform(train_raw, columns), transform(family, train_raw, params)))[steps]
        vx = np.column_stack((subset_transform(valid_raw, columns), transform(family, valid_raw, params)))[99:]
        for algorithm in ("catboost", "xgboost"):
            prediction = train(algorithm, x, train_y[steps], vx)
            if prediction.shape != valid_y[99:].shape:
                raise RuntimeError(f"{family}/{algorithm}: ожидается (N,2), получено {prediction.shape}")
            score = _score(np.full(len(prediction), validation_id, np.int32), np.arange(99, 20_000, dtype=np.int32), valid_y[99:], prediction)
            directory = args.output / family / algorithm; directory.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(directory / "validation_predictions.npz", seq_ix=np.full(len(prediction), validation_id, np.int32), step_in_seq=np.arange(99, 20_000, dtype=np.int32), targets=valid_y[99:], predictions=prediction, feature_names=np.asarray(names))
            dump(directory / "metrics.json", {"status": "smoke_completed", "family": family, "algorithm": algorithm, "architecture": "MultiRMSE" if algorithm == "catboost" else "multi_output_tree", "feature_count": len(names), "prediction_shape": list(prediction.shape), "metrics": score, "train_sequences": [train_id], "validation_sequences": [validation_id], "trees": 12})
            rows.append({"family": family, "algorithm": algorithm, "global_wp": score["weighted_pearson"], "prediction_shape": list(prediction.shape)})
    dump(args.output / "summary.json", {"status": "completed_verified", "rows": rows, "scope": "уменьшенный сквозной smoke; не результат B-очереди"})


if __name__ == "__main__":
    main()
