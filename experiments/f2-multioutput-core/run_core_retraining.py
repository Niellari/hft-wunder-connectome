"""Сравнение tie-aware F2-кандидатов с завершённым полным multioutput baseline.

Каждый запуск создаёт ровно одну нативную двухвыходную модель: CatBoost
MultiRMSE либо XGBoost multi_output_tree. Отдельных моделей для t0/t1 нет.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import psutil

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from hft.training.boosting_optuna import _load, _mapping, _read_sequence, _score
from hft.training.catboost_micro import FEATURE_COLUMNS, LAGS, EMA_SPANS, PRICE, VOLUME_TRADE, causal_ema, delta, feature_schema

SEED = 42
TREES = 300
PERMUTATION_ROWS = 8192
BOOTSTRAP_REPLICATES = 4000
SIZES = (128, 192, 256, 384)
CATBOOST = {"depth": 4, "learning_rate": 0.1609492908302991, "l2_leaf_reg": 0.001252123306041344, "random_strength": 1.976904446847513, "rsm": 0.8068756002993466}
XGBOOST = {"max_depth": 5, "learning_rate": 0.05099941750366501, "min_child_weight": 19.74076879748695, "subsample": 0.887847801371473, "colsample_bytree": 0.6003939968101376, "reg_lambda": 0.1755360591963206, "reg_alpha": 0.13997797105735274, "gamma": 2.728581516007416, "tree_method": "hist", "max_bin": 256}


def dump(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def shares(raw: np.ndarray) -> np.ndarray:
    positive = np.maximum(raw, 0.0); total = float(positive.sum())
    return np.zeros_like(raw) if total == 0 else positive / total


def xgb_importance(model: Any, x: np.ndarray, y: np.ndarray, names: list[str]) -> np.ndarray:
    """Совместная train-only permutation ΔMSE, без get_score для vector-leaf tree."""
    import xgboost as xgb
    rng = np.random.default_rng(SEED)
    baseline = model.predict(xgb.DMatrix(x, feature_names=names))
    base_loss = float(np.mean((baseline - y) ** 2)); result = np.empty(x.shape[1], np.float64); work = x.copy()
    for index in range(x.shape[1]):
        original = work[:, index].copy(); work[:, index] = original[rng.permutation(len(work))]
        result[index] = float(np.mean((model.predict(xgb.DMatrix(work, feature_names=names)) - y) ** 2) - base_loss)
        work[:, index] = original
    return result


def train_one(algorithm: str, train: int, names: list[str], prepared: Path, split: dict[str, Any], output: Path) -> dict[str, Any]:
    directory = output / f"n{len(names)}" / f"{algorithm}_train_{train}"; metrics_path = directory / "metrics.json"
    if metrics_path.exists() and (directory / "validation_predictions.npz").exists():
        return json.loads(metrics_path.read_text(encoding="utf-8"))
    directory.mkdir(parents=True, exist_ok=True); process = psutil.Process(); before = process.memory_info().rss; started = time.perf_counter()
    x, y, _, _ = _load(prepared / f"train_{train}.parquet", names)
    vx, vy, vs, vt = _load(prepared / "validation.parquet", names)
    if algorithm == "catboost":
        from catboost import CatBoostRegressor, Pool
        model = CatBoostRegressor(**CATBOOST, iterations=TREES, loss_function="MultiRMSE", random_seed=SEED, thread_count=4, allow_writing_files=False, verbose=False)
        model.fit(Pool(x, label=y, feature_names=names)); pred = model.predict(vx).astype(np.float32)
        model_path = directory / "model_multioutput.cbm"; model.save_model(model_path)
        raw = model.get_feature_importance(type="PredictionValuesChange").astype(np.float64); importance_type = "PredictionValuesChange: нативная общая importance MultiRMSE"
    elif algorithm == "xgboost":
        import xgboost as xgb
        model = xgb.train({**XGBOOST, "objective":"reg:squarederror", "multi_strategy":"multi_output_tree", "nthread":4, "seed":SEED}, xgb.DMatrix(x, label=y, feature_names=names), num_boost_round=TREES)
        pred = model.predict(xgb.DMatrix(vx, feature_names=names)).astype(np.float32)
        if pred.ndim != 2 or pred.shape[1] != 2 or "multi_output_tree" not in model.save_config(): raise RuntimeError("XGBoost не подтвердил native multi_output_tree")
        model_path = directory / "model_multioutput.json"; model.save_model(model_path)
        take = np.linspace(0, len(x)-1, min(PERMUTATION_ROWS, len(x)), dtype=np.int64); raw = xgb_importance(model, x[take], y[take], names); importance_type = "совместная permutation ΔMSE двух выходов, train-only 8192 строк"
    else: raise ValueError(algorithm)
    if pred.shape != vy.shape: raise RuntimeError(f"Ожидался прогноз (N,2), получен {pred.shape}")
    metrics = _score(vs, vt, vy, pred)
    np.savez_compressed(directory / "validation_predictions.npz", seq_ix=vs, step_in_seq=vt, targets=vy, predictions=pred, feature_names=np.asarray(names))
    with np.load(directory / "validation_predictions.npz") as saved:
        check = _score(saved["seq_ix"], saved["step_in_seq"], saved["targets"], saved["predictions"])
    if abs(check["weighted_pearson"] - metrics["weighted_pearson"]) > 1e-9: raise RuntimeError("Независимый rescore predictions не совпал")
    rows = [{"feature":name,"importance_raw":float(value),"importance_share_positive":float(part),"importance_type":importance_type,"raw_is_negative":bool(value < 0)} for name,value,part in zip(names,raw,shares(raw))]
    write_csv(directory / "importance_joint.csv", rows)
    record = {"algorithm":algorithm,"train":train,"model_count":1,"output_count":2,"feature_count":len(names),"feature_names":names,"seed":SEED,"trees":TREES,"split_sha256":split["sha256"],"metrics":metrics,"seconds":time.perf_counter()-started,"model":str(model_path),"model_bytes":model_path.stat().st_size,"importance":str(directory / "importance_joint.csv"),"importance_type":importance_type,"rss_delta_bytes":process.memory_info().rss-before,"rss_after_bytes":process.memory_info().rss,"status":"completed_verified"}
    dump(directory / "manifest.json", {"architecture":{"catboost":"MultiRMSE","xgboost":"multi_output_tree"},"source_prepared":str(prepared.resolve()),"split_sha256":split["sha256"],"warmup":99,"columns":names,"generator":"выбор только нужных F2 зависимостей при benchmark"})
    dump(metrics_path, record); return record


def sequence_stats(seq: np.ndarray, y: np.ndarray, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Достаточные weighted-моменты по seq для быстрого cluster bootstrap."""
    ids = np.unique(seq); result = np.empty((len(ids), 2, 6), np.float64)
    for i, identifier in enumerate(ids):
        take = seq == identifier; yy = np.clip(y[take], -2, 2).astype(np.float64); pp = np.clip(p[take], -2, 2).astype(np.float64); w = np.abs(yy)
        result[i,:,0] = w.sum(0); result[i,:,1] = (w*yy).sum(0); result[i,:,2] = (w*pp).sum(0); result[i,:,3] = (w*yy*yy).sum(0); result[i,:,4] = (w*pp*pp).sum(0); result[i,:,5] = (w*yy*pp).sum(0)
    return ids, result


def score_stats(stat: np.ndarray) -> np.ndarray:
    weight, sy, sp, sy2, sp2, syp = (stat[...,i] for i in range(6)); my = sy / weight; mp = sp / weight
    cov = syp / weight - my * mp; vy = sy2 / weight - my * my; vp = sp2 / weight - mp * mp
    return np.clip(cov / np.sqrt(np.maximum(vy*vp, 1e-30)), -1, 1).mean(-1)


def paired_bootstrap(candidate: Path, baseline: Path, seed: int) -> dict[str, float]:
    with np.load(candidate) as a, np.load(baseline) as b:
        if not (np.array_equal(a["seq_ix"],b["seq_ix"]) and np.array_equal(a["step_in_seq"],b["step_in_seq"]) and np.array_equal(a["targets"],b["targets"])): raise ValueError("Не выровнены predictions для paired bootstrap")
        ids, left = sequence_stats(a["seq_ix"],a["targets"],a["predictions"]); right_ids, right = sequence_stats(b["seq_ix"],b["targets"],b["predictions"])
    if not np.array_equal(ids,right_ids): raise ValueError("Не совпали dev sequence IDs")
    rng=np.random.default_rng(seed); picks=rng.integers(0,len(ids),size=(BOOTSTRAP_REPLICATES,len(ids))); delta=score_stats(left[picks].sum(1))-score_stats(right[picks].sum(1))
    return {"observed_delta":float(score_stats(left.sum(0)[None,:])[0]-score_stats(right.sum(0)[None,:])[0]),"bootstrap_mean":float(delta.mean()),"ci_low":float(np.quantile(delta,.025)),"ci_high":float(np.quantile(delta,.975)),"replicates":BOOTSTRAP_REPLICATES,"unit":"целая dev-последовательность"}


def subset_transform(raw: np.ndarray, names: list[str]) -> np.ndarray:
    """Вычисляет лишь требуемые raw/lag/EMA F2-колонки, сохраняя их порядок."""
    values: dict[str,np.ndarray] = {}
    for name in names:
        if name in FEATURE_COLUMNS: values[name] = raw[:, FEATURE_COLUMNS.index(name)]
    groups: dict[tuple[str,int],list[tuple[str,str]]] = {}
    for name in names:
        if name.startswith("p_delta_") or name.startswith("vt_delta_"):
            parts=name.split("_"); kind="_".join(parts[:2]); groups.setdefault((kind,int(parts[2])),[]).append((name,"_".join(parts[3:])))
        elif name.startswith("p_ema_") or name.startswith("vt_ema_"):
            parts=name.split("_"); kind="_".join(parts[:2]); groups.setdefault((kind,int(parts[2])),[]).append((name,"_".join(parts[3:])))
    for (kind,horizon), members in groups.items():
        bases=[item[1] for item in members]; matrix=raw[:,[FEATURE_COLUMNS.index(base) for base in bases]]
        made=delta(matrix,horizon) if kind.endswith("delta") else causal_ema(matrix,horizon)
        for index,(name,_) in enumerate(members): values[name]=made[:,index]
    return np.column_stack([values[name] for name in names]).astype(np.float32,copy=False)


def benchmark_one(model_path: Path, algorithm: str, names: list[str], data: Path, ids: list[int]) -> dict[str, Any]:
    """Одинаковый train1 CPU benchmark: raw→subset features→один predict (N,2)."""
    import xgboost as xgb
    source = __import__("pyarrow.parquet", fromlist=["ParquetFile"]).ParquetFile(data); mapping=_mapping(data)
    if algorithm == "catboost":
        from catboost import CatBoostRegressor
        model=CatBoostRegressor(); model.load_model(model_path); predict=lambda matrix: model.predict(matrix)
    else:
        model=xgb.Booster(); model.load_model(model_path); predict=lambda matrix: model.predict(xgb.DMatrix(matrix,feature_names=names))
    # Прогрев: одна полная sequence не включается в результат.
    _, raw, _ = _read_sequence(source,mapping[ids[0]],ids[0]); warm=subset_transform(raw,names); _=predict(warm[99:])
    generation=0.0; model_seconds=0.0; rows=0
    for identifier in ids:
        _, raw, _ = _read_sequence(source,mapping[identifier],identifier); start=time.perf_counter(); matrix=subset_transform(raw,names); generation += time.perf_counter()-start; start=time.perf_counter(); prediction=predict(matrix[99:]); model_seconds += time.perf_counter()-start
        if np.asarray(prediction).shape != (19901,2): raise RuntimeError("benchmark не получил один двухвыходный прогноз")
        rows += 19901
    total=generation+model_seconds
    return {"generation_seconds":generation,"model_seconds":model_seconds,"total_seconds":total,"rows":rows,"rows_per_second":rows/total,"thread_count":4,"warmup_sequence_excluded":ids[0],"generator":"subset_transform: только columns кандидата и их зависимости"}


def retained_importance(columns: list[str], baseline: Path, algorithm: str) -> float:
    """Доля positive importance полной модели, сохранённая кандидатом; не прогноз WP."""
    values=[]
    for train in (1,2,3):
        with (baseline/f"{algorithm}_train_{train}"/"importance_joint.csv").open(encoding="utf-8",newline="") as stream:
            rows=list(csv.DictReader(stream)); values.append(sum(float(row["importance_share_positive"]) for row in rows if row["feature"] in set(columns)))
    return float(np.mean(values))


def main() -> None:
    parser=argparse.ArgumentParser(); parser.add_argument("--prepared",type=Path,required=True); parser.add_argument("--split",type=Path,required=True); parser.add_argument("--candidates",type=Path,required=True); parser.add_argument("--baseline",type=Path,required=True); parser.add_argument("--data",type=Path,required=True); parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args(); args.output.mkdir(parents=True,exist_ok=True); split=json.loads(args.split.read_text(encoding="utf-8")); candidates={size:json.loads((args.candidates/f"f2_core_{size}.json").read_text(encoding="utf-8"))["ordered_columns"] for size in SIZES}
    if any(len(columns)!=size or len(columns)!=len(set(columns)) for size,columns in candidates.items()): raise ValueError("Нарушены candidate manifests")
    dump(args.output/"contract.json",{"architecture":{"catboost":{"loss_function":"MultiRMSE","one_model_per_train":True},"xgboost":{"multi_strategy":"multi_output_tree","one_model_per_train":True}},"sizes":SIZES,"seed":SEED,"trees":TREES,"split_sha256":split["sha256"],"baseline":str(args.baseline.resolve()),"no_new_feature_families":True})
    records=[]
    for size,columns in candidates.items():
        for algorithm in ("catboost","xgboost"):
            for train in (1,2,3): records.append(train_one(algorithm,train,columns,args.prepared,split,args.output))
    paired=[]
    for record in records:
        size=record["feature_count"]; baseline=args.baseline/f"{record['algorithm']}_train_{record['train']}"/"validation_predictions.npz"; candidate=args.output/f"n{size}"/f"{record['algorithm']}_train_{record['train']}"/"validation_predictions.npz"
        paired.append({"size":size,"algorithm":record["algorithm"],"train":record["train"],**paired_bootstrap(candidate,baseline,SEED+size*10+record["train"])})
    write_csv(args.output/"paired_bootstrap.csv",paired)
    summary=[]
    for size in SIZES:
        subset=[row for row in records if row["feature_count"]==size]; summary.append({"size":size,"mean_global_wp_six_models":float(np.mean([row["metrics"]["weighted_pearson"] for row in subset])),"mean_t0_wp_six_models":float(np.mean([row["metrics"]["t0"] for row in subset])),"mean_t1_wp_six_models":float(np.mean([row["metrics"]["t1"] for row in subset])),"mean_train_seconds":float(np.mean([row["seconds"] for row in subset])),"mean_model_bytes":float(np.mean([row["model_bytes"] for row in subset])),"mean_paired_delta":float(np.mean([row["observed_delta"] for row in paired if row["size"]==size])),"baseline_catboost_positive_importance_retained":retained_importance(candidates[size],args.baseline,"catboost"),"baseline_xgboost_positive_importance_retained":retained_importance(candidates[size],args.baseline,"xgboost")})
    # Скорость: одна реплика train_1 на backend, одинаковые 32 dev sequence.
    # Это измерение deployment-пути, а не дополнительное обучение.
    inference=[]; benchmark_ids=[int(item) for item in split["validation_ids"]]
    full_names=feature_schema("F2")
    for algorithm in ("catboost","xgboost"):
        inference.append({"size":660,"algorithm":algorithm,"train":1,"source":"full_f2_baseline",**benchmark_one(args.baseline/f"{algorithm}_train_1"/("model_multioutput.cbm" if algorithm=="catboost" else "model_multioutput.json"),algorithm,full_names,args.data,benchmark_ids)})
    for size,columns in candidates.items():
        for algorithm in ("catboost","xgboost"):
            inference.append({"size":size,"algorithm":algorithm,"train":1,"source":"candidate",**benchmark_one(args.output/f"n{size}"/f"{algorithm}_train_1"/("model_multioutput.cbm" if algorithm=="catboost" else "model_multioutput.json"),algorithm,columns,args.data,benchmark_ids)})
    write_csv(args.output/"cpu_inference_benchmark.csv",inference)
    write_csv(args.output/"summary.csv",summary); dump(args.output/"metrics.json",{"runs":records,"summary":summary,"paired_bootstrap":"paired_bootstrap.csv","cpu_inference_benchmark":"cpu_inference_benchmark.csv"})


if __name__ == "__main__": main()
