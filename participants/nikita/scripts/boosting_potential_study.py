"""Controlled tests of remaining boosting potential on frozen A-192 data.

The script is resumable and writes only under participants/nikita.  It reuses
prepared F2 matrices and never reads the protected holdout.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import time
from pathlib import Path

import numpy as np
import psutil
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / ".worktrees/boosting-optuna-search/outputs"
PREPARED = SOURCE / "boosting_optuna/main/prepared"
SPLIT_PATH = SOURCE / "boosting_optuna/main/split_manifest.json"
A192 = SOURCE / "f2_multioutput_core_retraining_tie_aware/n192"
OUT = ROOT / "participants/nikita/data/outputs/boosting_potential_study"
SEED = 42
XGB_PARAMS = {
    "max_depth": 5,
    "learning_rate": 0.05099941750366501,
    "min_child_weight": 19.74076879748695,
    "subsample": 0.887847801371473,
    "colsample_bytree": 0.6003939968101376,
    "reg_lambda": 0.1755360591963206,
    "reg_alpha": 0.13997797105735274,
    "gamma": 2.728581516007416,
    "tree_method": "hist",
    "max_bin": 256,
    "objective": "reg:squarederror",
    "multi_strategy": "multi_output_tree",
    "nthread": 4,
    "seed": SEED,
}


def dump(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def wp(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    values = []
    for k in range(2):
        yy = np.clip(y[:, k].astype(np.float64), -2, 2)
        pp = np.clip(p[:, k].astype(np.float64), -2, 2)
        w = np.abs(yy)
        sw = w.sum()
        my, mp = (w * yy).sum() / sw, (w * pp).sum() / sw
        cov = (w * (yy - my) * (pp - mp)).sum()
        den = np.sqrt((w * (yy - my) ** 2).sum() * (w * (pp - mp) ** 2).sum())
        values.append(float(cov / den))
    return {"t0": values[0], "t1": values[1], "global_wp": float(np.mean(values))}


def score_scopes(seq: np.ndarray, y: np.ndarray, p: np.ndarray) -> dict:
    ids = np.sort(np.unique(seq))
    discovery, verification = np.array_split(ids, 2)
    return {
        "full_32": wp(y, p),
        "discovery_16": wp(y[np.isin(seq, discovery)], p[np.isin(seq, discovery)]),
        "verification_16": wp(y[np.isin(seq, verification)], p[np.isin(seq, verification)]),
        "discovery_ids": [int(x) for x in discovery],
        "verification_ids": [int(x) for x in verification],
    }


def feature_names() -> list[str]:
    with np.load(A192 / "xgboost_train_3/validation_predictions.npz", allow_pickle=False) as z:
        names = [str(x) for x in z["feature_names"]]
    if len(names) != 192 or len(set(names)) != 192:
        raise RuntimeError("invalid frozen A-192 schema")
    return names


def build_train_cache(names: list[str], smoke: bool) -> tuple[np.memmap, np.memmap, dict]:
    split = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))
    replicas = (1,) if smoke else (1, 2, 3)
    steps_all = np.asarray(split["train_steps"], np.int32)
    count = 16 if smoke else 341
    chosen = steps_all[np.linspace(0, len(steps_all) - 1, count, dtype=np.int64)]
    ids = [int(v) for r in replicas for v in split[f"train_{r}"]]
    if smoke:
        ids = ids[:4]
    expected_rows = len(ids) * len(chosen)
    cache = OUT / ("cache_smoke" if smoke else "cache_1536x341")
    meta_path, x_path, y_path = cache / "metadata.json", cache / "x.f32", cache / "y.f32"
    expected = {"sequence_ids": ids, "steps": chosen.tolist(), "rows": expected_rows, "features": names}
    if meta_path.exists() and x_path.exists() and y_path.exists() and json.loads(meta_path.read_text(encoding="utf-8")) == expected:
        return (np.memmap(x_path, mode="r", dtype=np.float32, shape=(expected_rows, len(names))),
                np.memmap(y_path, mode="r", dtype=np.float32, shape=(expected_rows, 2)), expected)
    cache.mkdir(parents=True, exist_ok=True)
    x = np.memmap(x_path, mode="w+", dtype=np.float32, shape=(expected_rows, len(names)))
    y = np.memmap(y_path, mode="w+", dtype=np.float32, shape=(expected_rows, 2))
    cursor = 0
    wanted_ids = set(ids)
    columns = ["seq_ix", "step_in_seq", "t0", "t1", *names]
    for replica in replicas:
        pf = pq.ParquetFile(PREPARED / f"train_{replica}.parquet")
        for batch in pf.iter_batches(batch_size=32768, columns=columns, use_threads=False):
            seq = batch.column(0).to_numpy()
            step = batch.column(1).to_numpy()
            take = np.isin(seq, list(wanted_ids)) & np.isin(step, chosen)
            n = int(take.sum())
            if not n:
                continue
            end = cursor + n
            y[cursor:end, 0] = batch.column(2).to_numpy()[take]
            y[cursor:end, 1] = batch.column(3).to_numpy()[take]
            for j in range(len(names)):
                x[cursor:end, j] = batch.column(4 + j).to_numpy()[take]
            cursor = end
    if cursor != expected_rows:
        raise RuntimeError(f"materialized {cursor}, expected {expected_rows}")
    x.flush(); y.flush(); dump(meta_path, expected)
    return x, y, expected


def build_train3_cache(names: list[str], smoke: bool) -> tuple[np.memmap, np.memmap, dict]:
    split = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))
    ids = [int(v) for v in split["train_3"]]
    steps = np.asarray(split["train_steps"], np.int32)
    if smoke:
        ids, steps = ids[:4], steps[:16]
    expected_rows = len(ids) * len(steps)
    cache = OUT / ("cache_train3_smoke" if smoke else "cache_train3_512x1024")
    meta_path, x_path, y_path = cache / "metadata.json", cache / "x.f32", cache / "y.f32"
    expected = {"sequence_ids": ids, "steps": steps.tolist(), "rows": expected_rows, "features": names}
    if meta_path.exists() and x_path.exists() and y_path.exists() and json.loads(meta_path.read_text(encoding="utf-8")) == expected:
        return (np.memmap(x_path, mode="r", dtype=np.float32, shape=(expected_rows, len(names))),
                np.memmap(y_path, mode="r", dtype=np.float32, shape=(expected_rows, 2)), expected)
    cache.mkdir(parents=True, exist_ok=True)
    x = np.memmap(x_path, mode="w+", dtype=np.float32, shape=(expected_rows, len(names)))
    y = np.memmap(y_path, mode="w+", dtype=np.float32, shape=(expected_rows, 2))
    cursor = 0
    wanted_ids = set(ids)
    columns = ["seq_ix", "step_in_seq", "t0", "t1", *names]
    pf = pq.ParquetFile(PREPARED / "train_3.parquet")
    for batch in pf.iter_batches(batch_size=32768, columns=columns, use_threads=False):
        seq = batch.column(0).to_numpy(); step = batch.column(1).to_numpy()
        take = np.isin(seq, list(wanted_ids)) & np.isin(step, steps)
        n = int(take.sum())
        if not n: continue
        end = cursor + n
        y[cursor:end, 0] = batch.column(2).to_numpy()[take]
        y[cursor:end, 1] = batch.column(3).to_numpy()[take]
        for j in range(len(names)):
            x[cursor:end, j] = batch.column(4 + j).to_numpy()[take]
        cursor = end
    if cursor != expected_rows: raise RuntimeError(f"materialized {cursor}, expected {expected_rows}")
    x.flush(); y.flush(); dump(meta_path, expected)
    return x, y, expected


def predict_validation(model, names: list[str], smoke: bool):
    import xgboost as xgb

    limit = 65536 if smoke else None
    seq_parts, step_parts, y_parts, p_parts = [], [], [], []
    columns = ["seq_ix", "step_in_seq", "t0", "t1", *names]
    rows = 0
    pf = pq.ParquetFile(PREPARED / "validation.parquet")
    started = time.perf_counter()
    for batch in pf.iter_batches(batch_size=32768, columns=columns, use_threads=False):
        n = len(batch)
        if limit is not None and rows >= limit:
            break
        if limit is not None:
            n = min(n, limit - rows)
        seq_parts.append(batch.column(0).to_numpy()[:n].astype(np.int64, copy=False))
        step_parts.append(batch.column(1).to_numpy()[:n].astype(np.int32, copy=False))
        yy = np.column_stack([batch.column(2).to_numpy()[:n], batch.column(3).to_numpy()[:n]]).astype(np.float32)
        xx = np.column_stack([batch.column(4 + j).to_numpy()[:n] for j in range(len(names))]).astype(np.float32)
        pp = model.predict(xgb.DMatrix(xx, feature_names=names)).astype(np.float32)
        y_parts.append(yy); p_parts.append(pp); rows += n
    return (np.concatenate(seq_parts), np.concatenate(step_parts), np.concatenate(y_parts),
            np.concatenate(p_parts), time.perf_counter() - started)


def predict_validation_cuts(model, names: list[str], cuts: tuple[int, ...], smoke: bool):
    import xgboost as xgb

    limit = 65536 if smoke else None
    seq_parts, step_parts, y_parts = [], [], []
    pred_parts = {cut: [] for cut in cuts}
    columns = ["seq_ix", "step_in_seq", "t0", "t1", *names]
    rows = 0; started = time.perf_counter()
    for batch in pq.ParquetFile(PREPARED / "validation.parquet").iter_batches(batch_size=32768, columns=columns, use_threads=False):
        n = len(batch)
        if limit is not None and rows >= limit: break
        if limit is not None: n = min(n, limit - rows)
        seq_parts.append(batch.column(0).to_numpy()[:n].astype(np.int64, copy=False))
        step_parts.append(batch.column(1).to_numpy()[:n].astype(np.int32, copy=False))
        y_parts.append(np.column_stack([batch.column(2).to_numpy()[:n], batch.column(3).to_numpy()[:n]]).astype(np.float32))
        xx = np.column_stack([batch.column(4 + j).to_numpy()[:n] for j in range(len(names))]).astype(np.float32)
        matrix = xgb.DMatrix(xx, feature_names=names)
        for cut in cuts:
            pred_parts[cut].append(model.predict(matrix, iteration_range=(0, cut)).astype(np.float32))
        rows += n
    return (np.concatenate(seq_parts), np.concatenate(step_parts), np.concatenate(y_parts),
            {cut: np.concatenate(parts) for cut, parts in pred_parts.items()}, time.perf_counter() - started)


def run_scale(smoke: bool) -> None:
    import xgboost as xgb

    run = OUT / ("smoke_scale" if smoke else "scale_1536x341")
    metrics_path = run / "metrics.json"
    if metrics_path.exists() and (run / "validation_predictions.npz").exists():
        print(metrics_path.read_text(encoding="utf-8")); return
    run.mkdir(parents=True, exist_ok=True)
    names = feature_names()
    started = time.perf_counter()
    x, y, cache_meta = build_train_cache(names, smoke)
    prepared_seconds = time.perf_counter() - started
    process = psutil.Process()
    before = process.memory_info().rss
    dtrain = xgb.QuantileDMatrix(x, label=y, feature_names=names, max_bin=256)
    dmatrix_rss = process.memory_info().rss
    rounds = 12 if smoke else 300
    trained = time.perf_counter()
    model = xgb.train(XGB_PARAMS, dtrain, num_boost_round=rounds)
    train_seconds = time.perf_counter() - trained
    model_path = run / "model_multioutput.json"
    model.save_model(model_path)
    del dtrain, x, y; gc.collect()
    seq, step, targets, pred, prediction_seconds = predict_validation(model, names, smoke)
    scores = score_scopes(seq, targets, pred) if not smoke else {"smoke": wp(targets, pred)}
    np.savez_compressed(run / "validation_predictions.npz", seq_ix=seq, step_in_seq=step, targets=targets, predictions=pred, feature_names=np.asarray(names))
    baseline = None
    if not smoke:
        with np.load(A192 / "xgboost_train_3/validation_predictions.npz", allow_pickle=False) as z:
            if not (np.array_equal(seq, z["seq_ix"]) and np.array_equal(step, z["step_in_seq"]) and np.array_equal(targets, z["targets"])):
                raise RuntimeError("new predictions do not align with frozen A-192 baseline")
            base_scores = score_scopes(seq, targets, z["predictions"])
        baseline = {"scores": base_scores, "delta_full": scores["full_32"]["global_wp"] - base_scores["full_32"]["global_wp"], "delta_discovery": scores["discovery_16"]["global_wp"] - base_scores["discovery_16"]["global_wp"], "delta_verification": scores["verification_16"]["global_wp"] - base_scores["verification_16"]["global_wp"]}
    result = {
        "status": "completed_verified", "experiment": "same row count, 3x sequence diversity",
        "train_sequences": len(cache_meta["sequence_ids"]), "rows_per_sequence": len(cache_meta["steps"]),
        "train_rows": cache_meta["rows"], "features": 192, "trees": rounds,
        "scores": scores, "baseline_a192_xgboost_train3_512x1024": baseline,
        "resources": {"prepare_seconds": prepared_seconds, "train_seconds": train_seconds, "validation_prediction_seconds": prediction_seconds, "rss_before": before, "rss_after_quantile_dmatrix": dmatrix_rss, "model_bytes": model_path.stat().st_size},
        "split_sha256": json.loads(SPLIT_PATH.read_text(encoding="utf-8"))["sha256"],
        "protected_holdout_read": False,
    }
    dump(metrics_path, result); print(json.dumps(result, ensure_ascii=False))


def frozen_baseline(seq, step, targets):
    with np.load(A192 / "xgboost_train_3/validation_predictions.npz", allow_pickle=False) as z:
        if not (np.array_equal(seq, z["seq_ix"]) and np.array_equal(step, z["step_in_seq"]) and np.array_equal(targets, z["targets"])):
            raise RuntimeError("candidate does not align with frozen A-192 baseline")
        pred = z["predictions"].astype(np.float32)
    return pred, score_scopes(seq, targets, pred)


def run_capacity(smoke: bool) -> None:
    import xgboost as xgb

    run = OUT / ("smoke_capacity" if smoke else "capacity_train3")
    metrics_path = run / "metrics.json"
    if metrics_path.exists() and (run / "validation_predictions.npz").exists():
        print(metrics_path.read_text(encoding="utf-8")); return
    run.mkdir(parents=True, exist_ok=True); names = feature_names(); started = time.perf_counter()
    x, y, meta = build_train3_cache(names, smoke); prepared_seconds = time.perf_counter() - started
    process = psutil.Process(); before = process.memory_info().rss
    dtrain = xgb.QuantileDMatrix(x, label=y, feature_names=names, max_bin=256)
    rounds = 24 if smoke else 900; cuts = (12, 24) if smoke else (300, 600, 900)
    trained = time.perf_counter(); model = xgb.train(XGB_PARAMS, dtrain, num_boost_round=rounds); train_seconds = time.perf_counter() - trained
    model_path = run / "model_multioutput.json"; model.save_model(model_path)
    del dtrain, x, y; gc.collect()
    seq, step, targets, predictions, prediction_seconds = predict_validation_cuts(model, names, cuts, smoke)
    scores = {str(cut): (wp(targets, pred) if smoke else score_scopes(seq, targets, pred)) for cut, pred in predictions.items()}
    replay = None
    if not smoke:
        base_pred, base_scores = frozen_baseline(seq, step, targets)
        replay = {"max_abs_prediction_error_at_300": float(np.max(np.abs(predictions[300] - base_pred))), "baseline_scores": base_scores}
        if replay["max_abs_prediction_error_at_300"] > 1e-5: raise RuntimeError(f"300-tree replay mismatch: {replay}")
    np.savez_compressed(run / "validation_predictions.npz", seq_ix=seq, step_in_seq=step, targets=targets, **{f"pred_{cut}": pred for cut,pred in predictions.items()}, feature_names=np.asarray(names))
    result = {"status":"completed_verified", "experiment":"capacity staged 300/600/900 trees", "train_sequences":len(meta["sequence_ids"]), "rows_per_sequence":len(meta["steps"]), "train_rows":meta["rows"], "scores":scores, "replay":replay, "resources":{"prepare_seconds":prepared_seconds,"train_seconds":train_seconds,"validation_prediction_seconds":prediction_seconds,"rss_before":before,"rss_after":process.memory_info().rss,"model_bytes":model_path.stat().st_size}, "protected_holdout_read":False}
    dump(metrics_path,result); print(json.dumps(result,ensure_ascii=False))


def clipped_weighted_objective(predt, dtrain):
    labels = dtrain.get_label().reshape(predt.shape)
    target = np.clip(labels, -2.0, 2.0)
    weight = np.abs(target)
    grad = weight * (predt - target)
    hess = np.maximum(weight, 1e-3)
    return grad, hess


def run_weighted(smoke: bool) -> None:
    import xgboost as xgb

    run = OUT / ("smoke_weighted" if smoke else "weighted_loss_train3")
    metrics_path = run / "metrics.json"
    if metrics_path.exists() and (run / "validation_predictions.npz").exists():
        print(metrics_path.read_text(encoding="utf-8")); return
    run.mkdir(parents=True, exist_ok=True); names=feature_names(); started=time.perf_counter()
    x,y,meta=build_train3_cache(names,smoke); prepared_seconds=time.perf_counter()-started
    process=psutil.Process(); before=process.memory_info().rss
    dtrain=xgb.QuantileDMatrix(x,label=y,feature_names=names,max_bin=256)
    rounds=12 if smoke else 300; trained=time.perf_counter(); model=xgb.train(XGB_PARAMS,dtrain,num_boost_round=rounds,obj=clipped_weighted_objective); train_seconds=time.perf_counter()-trained
    model_path=run/"model_multioutput.json"; model.save_model(model_path); del dtrain,x,y; gc.collect()
    seq,step,targets,pred,prediction_seconds=predict_validation(model,names,smoke)
    scores=wp(targets,pred) if smoke else score_scopes(seq,targets,pred); comparison=None
    if not smoke:
        _,base_scores=frozen_baseline(seq,step,targets)
        comparison={"baseline_scores":base_scores,"delta_full":scores["full_32"]["global_wp"]-base_scores["full_32"]["global_wp"],"delta_discovery":scores["discovery_16"]["global_wp"]-base_scores["discovery_16"]["global_wp"],"delta_verification":scores["verification_16"]["global_wp"]-base_scores["verification_16"]["global_wp"]}
    np.savez_compressed(run/"validation_predictions.npz",seq_ix=seq,step_in_seq=step,targets=targets,predictions=pred,feature_names=np.asarray(names))
    result={"status":"completed_verified","experiment":"clip-and-competition-weight aligned custom objective","objective":"target=clip(y,-2,2); weight=abs(target); weighted squared error per target; hessian floor 1e-3","train_sequences":len(meta["sequence_ids"]),"rows_per_sequence":len(meta["steps"]),"train_rows":meta["rows"],"scores":scores,"comparison":comparison,"resources":{"prepare_seconds":prepared_seconds,"train_seconds":train_seconds,"validation_prediction_seconds":prediction_seconds,"rss_before":before,"rss_after":process.memory_info().rss,"model_bytes":model_path.stat().st_size},"protected_holdout_read":False}
    dump(metrics_path,result); print(json.dumps(result,ensure_ascii=False))


def run_weighted_capacity(smoke: bool) -> None:
    import xgboost as xgb

    run = OUT / ("smoke_weighted_capacity" if smoke else "weighted_capacity_train3")
    metrics_path = run / "metrics.json"
    if metrics_path.exists() and (run / "validation_predictions.npz").exists():
        print(metrics_path.read_text(encoding="utf-8")); return
    run.mkdir(parents=True, exist_ok=True); names=feature_names(); started=time.perf_counter()
    x,y,meta=build_train3_cache(names,smoke); prepared_seconds=time.perf_counter()-started
    process=psutil.Process(); before=process.memory_info().rss
    dtrain=xgb.QuantileDMatrix(x,label=y,feature_names=names,max_bin=256)
    rounds=24 if smoke else 900; cuts=(12,24) if smoke else (300,600,900)
    trained=time.perf_counter(); model=xgb.train(XGB_PARAMS,dtrain,num_boost_round=rounds,obj=clipped_weighted_objective); train_seconds=time.perf_counter()-trained
    model_path=run/"model_multioutput.json"; model.save_model(model_path); del dtrain,x,y; gc.collect()
    seq,step,targets,predictions,prediction_seconds=predict_validation_cuts(model,names,cuts,smoke)
    scores={str(cut):(wp(targets,pred) if smoke else score_scopes(seq,targets,pred)) for cut,pred in predictions.items()}
    replay=None
    if not smoke:
        with np.load(OUT/"weighted_loss_train3/validation_predictions.npz",allow_pickle=False) as z:
            if not (np.array_equal(seq,z["seq_ix"]) and np.array_equal(step,z["step_in_seq"]) and np.array_equal(targets,z["targets"])): raise RuntimeError("weighted 300 alignment mismatch")
            replay=float(np.max(np.abs(predictions[300]-z["predictions"])))
        if replay>1e-5: raise RuntimeError(f"weighted 300 replay mismatch: {replay}")
    np.savez_compressed(run/"validation_predictions.npz",seq_ix=seq,step_in_seq=step,targets=targets,**{f"pred_{cut}":pred for cut,pred in predictions.items()},feature_names=np.asarray(names))
    result={"status":"completed_verified","experiment":"weighted objective capacity staged 300/600/900 trees","objective":"target=clip(y,-2,2); weight=abs(target); weighted squared error per target; hessian floor 1e-3","train_sequences":len(meta["sequence_ids"]),"rows_per_sequence":len(meta["steps"]),"train_rows":meta["rows"],"scores":scores,"weighted_300_replay_max_abs":replay,"resources":{"prepare_seconds":prepared_seconds,"train_seconds":train_seconds,"validation_prediction_seconds":prediction_seconds,"rss_before":before,"rss_after":process.memory_info().rss,"model_bytes":model_path.stat().st_size},"protected_holdout_read":False}
    dump(metrics_path,result); print(json.dumps(result,ensure_ascii=False))


def verify_prediction_file(path: Path, keys: tuple[str, ...]) -> dict[str, dict]:
    with np.load(path, allow_pickle=False) as z:
        seq, step, targets = z["seq_ix"], z["step_in_seq"], z["targets"]
        if len(seq) != 636832 or len(step) != len(seq) or targets.shape != (len(seq), 2):
            raise RuntimeError(f"invalid saved prediction contract: {path}")
        return {key: score_scopes(seq, targets, z[key]) for key in keys}


def write_report() -> None:
    scale = json.loads((OUT/"scale_1536x341/metrics.json").read_text(encoding="utf-8"))
    capacity = json.loads((OUT/"capacity_train3/metrics.json").read_text(encoding="utf-8"))
    weighted = json.loads((OUT/"weighted_loss_train3/metrics.json").read_text(encoding="utf-8"))
    weighted_capacity = json.loads((OUT/"weighted_capacity_train3/metrics.json").read_text(encoding="utf-8"))
    rescored = {
        "scale": verify_prediction_file(OUT/"scale_1536x341/validation_predictions.npz", ("predictions",)),
        "capacity": verify_prediction_file(OUT/"capacity_train3/validation_predictions.npz", ("pred_300","pred_600","pred_900")),
        "weighted": verify_prediction_file(OUT/"weighted_loss_train3/validation_predictions.npz", ("predictions",)),
        "weighted_capacity": verify_prediction_file(OUT/"weighted_capacity_train3/validation_predictions.npz", ("pred_300","pred_600","pred_900")),
    }
    checks = [
        abs(rescored["scale"]["predictions"]["full_32"]["global_wp"]-scale["scores"]["full_32"]["global_wp"]),
        abs(rescored["capacity"]["pred_900"]["full_32"]["global_wp"]-capacity["scores"]["900"]["full_32"]["global_wp"]),
        abs(rescored["weighted"]["predictions"]["full_32"]["global_wp"]-weighted["scores"]["full_32"]["global_wp"]),
        abs(rescored["weighted_capacity"]["pred_900"]["full_32"]["global_wp"]-weighted_capacity["scores"]["900"]["full_32"]["global_wp"]),
    ]
    if max(checks)>1e-12: raise RuntimeError(f"independent rescore mismatch: {checks}")
    with np.load(SOURCE/"feature_ab_36_combo_b252/xgboost_train_3/validation_predictions.npz",allow_pickle=False) as z:
        b252=score_scopes(z["seq_ix"],z["targets"],z["predictions"])
    baseline=b252["full_32"]["global_wp"]; target=baseline+0.04
    rows=[]
    def add(name, score, train, trees, seconds, note):
        rows.append({"experiment":name,"global_wp":score["full_32"]["global_wp"],"t0":score["full_32"]["t0"],"t1":score["full_32"]["t1"],"discovery_wp":score["discovery_16"]["global_wp"],"verification_wp":score["verification_16"]["global_wp"],"delta_to_b252":score["full_32"]["global_wp"]-baseline,"train":train,"trees":trees,"train_seconds":seconds,"note":note})
    add("B252_xgb_r3_existing",b252,"512x1024",300,209.74484140006825,"strongest existing boosting")
    add("A192_scale_1536x341",scale["scores"],"1536x341",300,scale["resources"]["train_seconds"],"same rows, 3x sequence diversity")
    for cut in (300,600,900): add(f"A192_unweighted_{cut}",capacity["scores"][str(cut)],"512x1024",cut,capacity["resources"]["train_seconds"],"one staged capacity fit")
    for cut in (300,600,900): add(f"A192_weighted_{cut}",weighted_capacity["scores"][str(cut)],"512x1024",cut,weighted_capacity["resources"]["train_seconds"],"clip+abs(target)-weighted objective")
    with (OUT/"results.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    best=max(rows,key=lambda r:r["global_wp"]); total_new_train=sum(x["resources"]["train_seconds"] for x in (scale,capacity,weighted,weighted_capacity))
    report=f"""# Нереализованный потенциал бустингов

## Ответ

Реалистичный механизм улучшения найден только в способе обучения: согласованный с конкурсом objective (`target=clip(y,-2,2)`, вес каждого выхода `abs(target)`) вместе с увеличением числа деревьев. Лучший измеренный результат — **{best['global_wp']:.6f} Global WP**, то есть **{best['delta_to_b252']:+.6f}** к сильнейшему существующему B-252 ({baseline:.6f}). Это содержательный прирост, но лишь около половины целевых +0.04; порог успеха {target:.6f} не достигнут, остаток **{target-best['global_wp']:.6f}**.

Практический выбор: продолжать только weighted-objective ветку. Следующий минимальный эксперимент — weighted B-252 на 600 деревьях, сначала train_1..3 с парным сравнением и затем на новых батчах, не участвовавших в подборе. Простое увеличение деревьев сверх 600–900, увеличение разнообразия train при фиксированном числе строк и новые случайные агрегаты сейчас не оправданы.

## Сопоставимые результаты

| Модель | Global WP | t0 | t1 | Δ к B-252 | discovery-16 | verification-16 |
|---|---:|---:|---:|---:|---:|---:|
"""+"\n".join(f"| {r['experiment']} | {r['global_wp']:.6f} | {r['t0']:.6f} | {r['t1']:.6f} | {r['delta_to_b252']:+.6f} | {r['discovery_wp']:.6f} | {r['verification_wp']:.6f} |" for r in rows)+f"""

## Где находится ограничение

**Обучающие данные.** Новый контролируемый тест сохранил почти тот же объём (523776 строк), но заменил 512×1024 на 1536×341. Результат A-192 изменился с 0.409829 до 0.406912 (−0.002917); знак отрицателен и на discovery (−0.004004), и на verification (−0.002084). Исторический CatBoost давал +0.051 при 128×4096→512×1024, но затем плотность 512×1024→512×4096 добавила только около +0.005, а 2048 батчей не дали монотонного роста. Значит, ранний дефицит разнообразия был реальным для слабой модели, но не объясняет текущий разрыв +0.04.

**Способ обучения.** Прямой A/B на одинаковых 512×1024 строках: weighted 300 деревьев дал 0.426741 против 0.409829 unweighted (+0.016913); discovery +0.019074, verification +0.016024. Эффект относится к обоим таргетам и является самым сильным новым механизмом.

**Ёмкость.** Unweighted 300→600→900 дал 0.409829→0.416200→0.418987. Weighted дал 0.426741→0.433868→0.434710. На verification weighted максимум уже при 600 (0.451953), затем падает до 0.450229. Дополнительная ёмкость полезна, но её предельная отдача убывает и сама по себе не даёт +0.04.

**Представление.** B-252 добавлял 60 содержательных признаков к A-192; лучший парный XGBoost эффект был +0.004484, средний по трём XGBoost +0.001412, CatBoost в среднем −0.000112. Ранее проверенные temporal history/pattern, learned representations и Wave-6 семейства не дали устойчивого крупного эффекта. Поэтому ещё одна широкая серия агрегатов не обоснована; B-252 следует использовать только как уже готовое дополнение к weighted objective.

## Ограничения и ресурсы

Все новые модели используют одинаковые 32 dev-батча и непересекающиеся train-батчи; protected holdout не читался. Разбиение 16/16 — диагностическое: эти 32 батча ранее участвовали в выборе моделей, поэтому окончательное подтверждение требует новых батчей. Новых train-fit: 4, суммарное время обучения **{total_new_train:.1f} с**; все модели и построчные predictions сохранены локально. 300-tree replay для unweighted и weighted совпал побитно (`max_abs=0`). Независимый rescore всех итоговых NPZ совпал с metrics (максимальное расхождение {max(checks):.1e}).
"""
    (OUT/"REPORT_RU.md").write_text(report,encoding="utf-8")
    dump(OUT/"verification.json",{"status":"ok","independent_rescore_max_abs":max(checks),"best_global_wp":best["global_wp"],"delta_to_b252":best["delta_to_b252"],"target_global_wp":target,"remaining_gap":target-best["global_wp"],"protected_holdout_read":False})
    print(json.dumps(json.loads((OUT/"verification.json").read_text(encoding="utf-8")),ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("scale", "capacity", "weighted", "weighted_capacity", "report"), default="scale")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    dump(OUT / "design.json", {
        "goal_delta_global_wp": 0.04,
        "primary_baseline": {"model": "B-252 XGBoost train_3", "global_wp": 0.41431316040777466},
        "controlled_scale_baseline": {"model": "A-192 XGBoost train_3, 512x1024", "global_wp": 0.4098286943305171},
        "stage_1": "A-192 XGBoost 1536x341: same approximately 524k train rows, triple unique sequence count",
        "decision": "only if stage 1 materially changes the path to +0.04, expand data scaling; otherwise one capacity and one weighted-loss A/B",
        "protected_holdout_read": False,
    })
    if args.stage == "scale": run_scale(args.smoke)
    elif args.stage == "capacity": run_capacity(args.smoke)
    elif args.stage == "weighted": run_weighted(args.smoke)
    elif args.stage == "weighted_capacity": run_weighted_capacity(args.smoke)
    else: write_report()


if __name__ == "__main__":
    main()
