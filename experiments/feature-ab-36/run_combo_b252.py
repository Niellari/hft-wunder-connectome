"""One reproducible combined A-192 versus B-252 experiment.

B is deliberately composed from the exact successful feature_ab_36 generators:
RESID(8), LEAD(8), DETREND(4), canonical-v1 BOCPD(12),
R12/GROUP_PCA_VOLUME(12), and R06/GROUP_PCA_PRICE(16).  R11 is excluded.
"""
from __future__ import annotations

import argparse, hashlib, json, os, sys, time, traceback
from pathlib import Path

import numpy as np
import psutil
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "experiments" / "f2-multioutput-core")); sys.path.insert(0, str(ROOT / "experiments" / "feature-ab-36"))
from hft.features.feature_ab36 import PRICE_GROUPS, family_schema, fit, transform
from hft.features.feature_ab36_canonical import BOCPDParams, EPS as BOCPD_EPS, price_aggregates
from hft.training.boosting_optuna import _mapping, _read_sequence, _score
from run_core_retraining import CATBOOST, XGBOOST, subset_transform
from run_registry import _xgb_file_is_multi_output_tree, _xgb_multioutput_split_importance

FAMILIES = ("RESID", "LEAD", "DETREND", "BOCPD", "R12", "R06")
WIDTHS = {"RESID": 8, "LEAD": 8, "DETREND": 4, "BOCPD": 12, "R12": 12, "R06": 16}

def dump(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True); path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")

def serial(params: object) -> object:
    return params.serializable() if hasattr(params, "serializable") else None

def digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

def fit_params(source: pq.ParquetFile, mapping: dict[int,int], ids: list[int], steps: np.ndarray, cache: Path) -> tuple[dict, dict]:
    # Canonical BOCPD calibration is on complete train-only sequences.  R06/R12
    # retain their exact successful historical 512×1024 sampled-row calibration.
    # Exact BOCPD calibration is materialised as its four aggregate deltas on
    # disk.  It is mathematically identical to fit_bocpd(full_sequences), but
    # never retains 512 raw (20_000,112) arrays in RAM.
    changes = np.lib.format.open_memmap(cache / "bocpd_train_deltas.npy", mode="w+", dtype=np.float64, shape=(len(ids) * 19999, 4))
    sampled = []; cursor = 0
    for identifier in ids:
        raw = _read_sequence(source, mapping[identifier], identifier)[1]
        aggregate = price_aggregates(raw, PRICE_GROUPS)
        changes[cursor:cursor + 19999] = np.diff(aggregate, axis=0); cursor += 19999
        sampled.append(raw[steps])
    changes.flush(); del changes
    changes = np.load(cache / "bocpd_train_deltas.npy", mmap_mode="r")
    median = np.median(changes, axis=0); quartiles = np.quantile(changes, [.25, .75], axis=0); mad = np.median(np.abs(changes - median), axis=0)
    fallback = np.empty(4, np.float64)
    for group in range(4):
        absolute = np.abs(changes[:, group] - median[group]); nonzero = absolute[absolute > 0]
        fallback[group] = np.median(nonzero) if len(nonzero) else 0.0
    bocpd = BOCPDParams(median, np.maximum.reduce(((quartiles[1]-quartiles[0])/1.349, mad*1.4826, fallback, np.full(4, BOCPD_EPS))))
    params = {}
    for family in FAMILIES:
        params[family] = bocpd if family == "BOCPD" else fit(family, sampled)
        if len(family_schema(family, params[family])) != WIDTHS[family]:
            raise RuntimeError(f"{family}: schema width mismatch")
    payload = {family: serial(params[family]) for family in FAMILIES}
    return params, payload

def feature_names(base: list[str], params: dict) -> list[str]:
    tail = [name for family in FAMILIES for name in family_schema(family, params[family])]
    names = base + tail
    if len(names) != 252 or len(set(names)) != len(names):
        raise RuntimeError(f"B schema invalid: {len(names)} columns / duplicate names")
    return names

def matrix(raw: np.ndarray, base: list[str], params: dict) -> np.ndarray:
    parts = [subset_transform(raw, base)]
    for family in FAMILIES:
        added = transform(family, raw, params[family])
        if added.shape != (len(raw), WIDTHS[family]) or not np.isfinite(added).all():
            raise RuntimeError(f"{family}: invalid transformed matrix {added.shape}")
        parts.append(added)
    return np.column_stack(parts).astype(np.float32, copy=False)

def materialize(source, mapping, ids, base, params, steps):
    n = len(ids) * len(steps); x = np.empty((n, 252), np.float32); y = np.empty((n, 2), np.float32); seq = np.empty(n, np.int32); step = np.empty(n, np.int32)
    cursor = 0
    for identifier in ids:
        _, raw, target = _read_sequence(source, mapping[identifier], identifier)
        end = cursor + len(steps); x[cursor:end] = matrix(raw, base, params)[steps]; y[cursor:end] = target[steps]; seq[cursor:end] = identifier; step[cursor:end] = steps
        cursor = end
    return x, y, seq, step

def fit_model(algorithm, x, y, vx, names, directory):
    if algorithm == "catboost":
        from catboost import CatBoostRegressor, Pool
        model = CatBoostRegressor(**CATBOOST, iterations=300, loss_function="MultiRMSE", random_seed=42, thread_count=4, allow_writing_files=False, verbose=False)
        model.fit(Pool(x, label=y, feature_names=names)); prediction = model.predict(vx).astype(np.float32); path = directory / "model_multioutput.cbm"; model.save_model(path)
        importance = {name: float(v) for name, v in zip(names, model.get_feature_importance(), strict=True)}
    else:
        import xgboost as xgb
        model = xgb.train({**XGBOOST, "objective":"reg:squarederror", "multi_strategy":"multi_output_tree", "nthread":4, "seed":42}, xgb.DMatrix(x, label=y, feature_names=names), num_boost_round=300)
        prediction = model.predict(xgb.DMatrix(vx, feature_names=names)).astype(np.float32); path = directory / "model_multioutput.json"; model.save_model(path)
        if not _xgb_file_is_multi_output_tree(path): raise RuntimeError("XGBoost model is not persisted multi_output_tree")
        importance = _xgb_multioutput_split_importance(path, names)
    if prediction.shape != (len(vx), 2): raise RuntimeError(f"invalid prediction shape {prediction.shape}")
    return prediction, path, importance

def run_cpu(source, mapping, validation_ids, base, params, algorithm, model_path, names):
    """Full dev inference: feature generation plus model prediction, sequentially."""
    if algorithm == "catboost":
        from catboost import CatBoostRegressor
        model = CatBoostRegressor(); model.load_model(model_path)
        predict = lambda x: model.predict(x)
    else:
        import xgboost as xgb
        model = xgb.Booster(); model.load_model(model_path)
        predict = lambda x: model.predict(xgb.DMatrix(x, feature_names=names))
    generation, prediction, rows = [], [], 0
    for identifier in validation_ids:
        _, raw, _ = _read_sequence(source, mapping[identifier], identifier)
        t = time.perf_counter(); x = matrix(raw, base, params)[99:]; generation.append(time.perf_counter()-t)
        t = time.perf_counter(); predict(x); prediction.append(time.perf_counter()-t); rows += len(x)
    total = sum(generation) + sum(prediction)
    return {"scope":"full_32_dev_sequences_feature_generation_plus_model", "rows":rows, "generation_seconds":sum(generation), "prediction_seconds":sum(prediction), "total_seconds":total, "rows_per_second":rows/total, "per_sequence_total_p50_seconds":float(np.median(np.asarray(generation)+np.asarray(prediction))), "per_sequence_total_p95_seconds":float(np.quantile(np.asarray(generation)+np.asarray(prediction), .95)), "per_sequence_total_max_seconds":float(np.max(np.asarray(generation)+np.asarray(prediction)))}

def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--data", type=Path, required=True); parser.add_argument("--split",type=Path,required=True); parser.add_argument("--a-manifest",type=Path,required=True); parser.add_argument("--output",type=Path,required=True); parser.add_argument("--smoke",action="store_true")
    args=parser.parse_args(); split=json.loads(args.split.read_text()); a=json.loads(args.a_manifest.read_text()); base=a["candidate"]["ordered_columns"]
    if a.get("status") != "frozen_verified" or len(base)!=192: raise RuntimeError("frozen A-192 manifest invalid")
    source=pq.ParquetFile(args.data); mapping=_mapping(args.data); args.output.mkdir(parents=True, exist_ok=True)
    if args.smoke:
        train_ids=[int(split["train_1"][0])]; validation_ids=[int(split["validation_ids"][0])]; train_steps=np.asarray(split["train_steps"][:64],np.int64); valid_steps=np.arange(99,512,dtype=np.int64); replicas=(1,); rounds=12
    else:
        validation_ids=[int(i) for i in split["validation_ids"]]; train_steps=np.asarray(split["train_steps"],np.int64); valid_steps=np.arange(99,20000,dtype=np.int64); replicas=(1,2,3); rounds=300
    dump(args.output/"experiment_contract.json", {"status":"running", "A":"frozen_tie_aware_F2_192", "B_width":252, "families":list(FAMILIES), "widths":WIDTHS, "R06":"GROUP_PCA_PRICE(16), exact successful feature_ab_36 generator", "R11":"MICRO4_EVENTS(24), excluded", "R12":"GROUP_PCA_VOLUME(12), train-only PCA", "canonical_bocpd":"canonical-v1", "split_sha256":split["sha256"], "smoke":args.smoke})
    all_records=[]; process=psutil.Process()
    for replica in replicas:
        ids=train_ids if args.smoke else [int(i) for i in split[f"train_{replica}"]]
        cache = args.output / "calibration" / f"train_{replica}"; cache.mkdir(parents=True, exist_ok=True)
        params,payload=fit_params(source,mapping,ids,train_steps,cache); names=feature_names(base,params); phash=digest(payload)
        dump(args.output/f"parameters_train_{replica}.json", {"parameters":payload,"sha256":phash,"fit_rows":"complete sequences for canonical BOCPD; sampled 1024 rows per sequence for R06/R12"})
        x,y,_,_=materialize(source,mapping,ids,base,params,train_steps); vx,vy,vs,vt=materialize(source,mapping,validation_ids,base,params,valid_steps)
        for algorithm in ("catboost","xgboost"):
            directory=args.output/f"{algorithm}_train_{replica}"; directory.mkdir(exist_ok=True); metrics_path=directory/"metrics.json"
            if metrics_path.exists() and (directory/"validation_predictions.npz").exists(): all_records.append(json.loads(metrics_path.read_text())); continue
            started=time.perf_counter(); before=process.memory_info().rss
            if rounds != 300:
                # Compact smoke retains the exact feature path while limiting trees.
                if algorithm=="catboost":
                    from catboost import CatBoostRegressor
                    model=CatBoostRegressor(iterations=rounds,depth=4,learning_rate=.16,loss_function="MultiRMSE",random_seed=42,thread_count=4,allow_writing_files=False,verbose=False); model.fit(x,y); prediction=model.predict(vx).astype(np.float32); path=directory/"model_multioutput.cbm"; model.save_model(path); importance={n:float(v) for n,v in zip(names,model.get_feature_importance(),strict=True)}
                else:
                    import xgboost as xgb
                    model=xgb.train({"objective":"reg:squarederror","multi_strategy":"multi_output_tree","max_depth":5,"tree_method":"hist","max_bin":256,"nthread":4,"seed":42},xgb.DMatrix(x,label=y,feature_names=names),num_boost_round=rounds); prediction=model.predict(xgb.DMatrix(vx,feature_names=names)).astype(np.float32); path=directory/"model_multioutput.json"; model.save_model(path); importance=_xgb_multioutput_split_importance(path,names)
            else: prediction,path,importance=fit_model(algorithm,x,y,vx,names,directory)
            metrics=_score(vs,vt,vy,prediction); np.savez_compressed(directory/"validation_predictions.npz",seq_ix=vs,step_in_seq=vt,targets=vy,predictions=prediction,feature_names=np.asarray(names))
            with np.load(directory/"validation_predictions.npz") as z: independent=_score(z["seq_ix"],z["step_in_seq"],z["targets"],z["predictions"])
            if abs(metrics["weighted_pearson"]-independent["weighted_pearson"])>1e-12: raise RuntimeError("independent rescore mismatch")
            cpu=run_cpu(source,mapping,validation_ids,base,params,algorithm,path,names) if not args.smoke else {}
            (directory/"feature_importance.json").write_text(json.dumps({"method":"PredictionValuesChange" if algorithm=="catboost" else "native_tree_split_count","importance":importance},indent=2),encoding="utf-8")
            baseline=next(m["metrics"]["weighted_pearson"] for m in a["models"] if m["algorithm"]==algorithm and m["train_replica"]==replica)
            record={"status":"smoke_completed" if args.smoke else "completed_verified","algorithm":algorithm,"train_replica":replica,"architecture":"MultiRMSE" if algorithm=="catboost" else "multi_output_tree","feature_count":len(names),"feature_names":names,"metrics":metrics,"independent_rescore":independent,"paired_delta_to_A_192":metrics["weighted_pearson"]-baseline,"seconds":time.perf_counter()-started,"rss_delta_bytes":process.memory_info().rss-before,"model":str(path),"model_bytes":path.stat().st_size,"prediction_shape":list(prediction.shape),"parameters_sha256":phash,"cpu_inference":cpu,"importance_method":"PredictionValuesChange" if algorithm=="catboost" else "native_tree_split_count"}; dump(metrics_path,record); all_records.append(record)
        del x,y,vx,vy
    status="smoke_completed" if args.smoke else "completed_verified"; dump(args.output/"summary.json", {"status":status,"records":all_records}); dump(args.output/"process.json", {"status":"completed","pid":os.getpid(),"finished_unix":time.time(),"smoke":args.smoke})

if __name__=="__main__":
    try: main()
    except BaseException as error:
        # output path is known from argv only after parse; error remains on stderr for resumable diagnosis.
        traceback.print_exc(); raise
