"""Фиксация утверждённой точки A: tie-aware F2 из 192 признаков.

Скрипт не обучает и не пересобирает кандидата. Он проверяет шесть уже
сохранённых артефактов, независимо пересчитывает метрику из predictions и
записывает неизменяемый манифест с хешами входов.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from hft.training.boosting_optuna import _score


EXPECTED_MEAN = 0.4047825364856686


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def dump(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    candidate = json.loads(args.candidate.read_text(encoding="utf-8"))
    columns = candidate["ordered_columns"]
    if candidate.get("schema_id") != "f2-multioutput-core-hypothesis-192-v2-tie-aware" or len(columns) != 192:
        raise ValueError("Кандидат A не является утверждённым tie-aware F2-192")
    if len(columns) != len(set(columns)):
        raise ValueError("В колонках A обнаружены повторы")

    split = json.loads(args.split.read_text(encoding="utf-8"))
    records: list[dict[str, Any]] = []
    for algorithm, suffix in (("catboost", ".cbm"), ("xgboost", ".json")):
        for train in (1, 2, 3):
            directory = args.baseline / f"{algorithm}_train_{train}"
            metrics_path = directory / "metrics.json"
            prediction_path = directory / "validation_predictions.npz"
            model_path = directory / f"model_multioutput{suffix}"
            for required in (metrics_path, prediction_path, model_path):
                if not required.is_file():
                    raise FileNotFoundError(f"Отсутствует обязательный артефакт A: {required}")
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            if metrics["feature_names"] != columns or metrics["feature_count"] != 192:
                raise ValueError(f"Нарушен порядок колонок A в {directory}")
            if metrics["split_sha256"] != split["sha256"]:
                raise ValueError(f"Нарушен split A в {directory}")
            with np.load(prediction_path) as saved:
                prediction = saved["predictions"]
                if prediction.ndim != 2 or prediction.shape[1] != 2:
                    raise ValueError(f"Прогноз A обязан быть (N,2): {prediction_path}")
                rescored = _score(saved["seq_ix"], saved["step_in_seq"], saved["targets"], prediction)
            stored = metrics["metrics"]
            if abs(rescored["weighted_pearson"] - stored["weighted_pearson"]) > 1e-12:
                raise ValueError(f"Независимый rescore не совпал: {directory}")
            records.append({
                "algorithm": algorithm,
                "train_replica": train,
                "metrics": rescored,
                "model": {"path": str(model_path.resolve()), "sha256": sha256(model_path), "bytes": model_path.stat().st_size},
                "predictions": {"path": str(prediction_path.resolve()), "sha256": sha256(prediction_path), "bytes": prediction_path.stat().st_size},
                "metrics_json_sha256": sha256(metrics_path),
            })
    mean = float(np.mean([item["metrics"]["weighted_pearson"] for item in records]))
    if abs(mean - EXPECTED_MEAN) > 1e-12:
        raise ValueError(f"Средний Global WP A {mean:.16f} не равен утверждённому")
    manifest = {
        "status": "frozen_verified",
        "point": "A_192_tie_aware",
        "architecture": {"catboost": "MultiRMSE", "xgboost": "multi_output_tree", "models": 6, "outputs_per_model": 2},
        "candidate": {"path": str(args.candidate.resolve()), "sha256": sha256(args.candidate), "schema_id": candidate["schema_id"], "ordered_columns": columns},
        "split": {
            "path": str(args.split.resolve()),
            "sha256": split["sha256"],
            "train_replicas": {f"train_{number}": split[f"train_{number}"] for number in (1, 2, 3)},
            "train_steps": split["train_steps"],
            "validation_ids": split["validation_ids"],
            "validation_post_warmup_rows": split["validation_post_warmup_rows"],
        },
        "protocol": {"seed": 42, "trees": 300, "warmup": 99, "train_rows_per_sequence": 1024, "validation_rows": 636832},
        "approved_mean_global_wp": EXPECTED_MEAN,
        "independently_rescored_mean_global_wp": mean,
        "models": records,
    }
    dump(args.output / "a_manifest.json", manifest)


if __name__ == "__main__":
    main()
