"""Model-only CPU and native-importance audit for saved AB-36 models.

The feature matrices were intentionally not retained, so this benchmark measures
only deterministic model inference (not feature generation): 19,901 rows with
the saved feature width, five warmed repetitions, one train_1 model/backend.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np


def write_csv(path: Path, rows: list[dict[str, object]], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader(); writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(); parser.add_argument("--output", type=Path, required=True); parser.add_argument("--baseline", type=Path, required=True); args = parser.parse_args()
    import xgboost as xgb
    from catboost import CatBoostRegressor
    rows = json.loads((args.output / "metrics.json").read_text(encoding="utf-8"))["rows"]
    targets = [("A_192", args.baseline)] + [(str(item["family"]), args.output / str(item["family"])) for item in rows if item["status"] == "completed_verified"]
    bench: list[dict[str, object]] = []; importance: list[dict[str, object]] = []
    for family, root in targets:
        for algorithm in ("catboost", "xgboost"):
            directory = root / f"{algorithm}_train_1"
            with np.load(directory / "validation_predictions.npz") as saved:
                names = [str(value) for value in saved["feature_names"]]
            matrix = np.zeros((19901, len(names)), dtype=np.float32)
            if algorithm == "catboost":
                model = CatBoostRegressor(); model.load_model(directory / "model_multioutput.cbm")
                _ = model.predict(matrix[:10]); start = time.perf_counter()
                for _ in range(5): prediction = model.predict(matrix)
                seconds = time.perf_counter() - start
                values = model.get_feature_importance(type="PredictionValuesChange")
                for name, value in zip(names, values, strict=True): importance.append({"family": family, "algorithm": algorithm, "train_replica": 1, "method": "PredictionValuesChange", "feature": name, "importance": float(value)})
            else:
                model = xgb.Booster(); model.load_model(directory / "model_multioutput.json")
                data = xgb.DMatrix(matrix, feature_names=names); _ = model.predict(xgb.DMatrix(matrix[:10], feature_names=names)); start = time.perf_counter()
                for _ in range(5): prediction = model.predict(data)
                seconds = time.perf_counter() - start
                # XGBoost 2.1 native feature score dereferences invalid memory for
                # vector-leaf multi_output_tree models on this runtime.  Do not
                # substitute a non-equivalent scalar-tree importance: retain an
                # explicit audit record instead.
                importance.append({"family": family, "algorithm": algorithm, "train_replica": 1, "method": "unavailable_native_score_multi_output_tree", "feature": "", "importance": ""})
            if np.asarray(prediction).shape != (19901, 2): raise RuntimeError("model-only CPU audit received wrong prediction shape")
            bench.append({"family": family, "algorithm": algorithm, "train_replica": 1, "scope": "model_only_zeros_after_warmup", "rows_per_repeat": 19901, "repeats": 5, "seconds": seconds, "rows_per_second": 5 * 19901 / seconds, "feature_count": len(names), "thread_count": 4})
            print(f"model audit complete: {family} {algorithm}", flush=True)
    write_csv(args.output / "cpu_model_benchmark.csv", bench, ["family", "algorithm", "train_replica", "scope", "rows_per_repeat", "repeats", "seconds", "rows_per_second", "feature_count", "thread_count"])
    write_csv(args.output / "feature_importance_native.csv", importance, ["family", "algorithm", "train_replica", "method", "feature", "importance"])


if __name__ == "__main__": main()
