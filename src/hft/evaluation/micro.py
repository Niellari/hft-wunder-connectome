"""CatBoost-only F2 component ablation plus a one-time train-role check."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from catboost import CatBoostRegressor

from hft.utils import TARGET_COLUMNS, WARMUP
from hft.training.catboost_micro import (
    SEED, SEQUENCE_LENGTH, feature_schema, fit_parameters, materialize, read_mapping,
    read_sequence, run_catboost, stable_order, transform, exact_score, FeatureParameters,
    dump_json,
)


NEW_SETS = ("F2-PD", "F2-P", "F2-VT")
BOOTSTRAPS = 1000


def artifact_score(path: Path) -> tuple[dict[str, object], dict[str, np.ndarray]]:
    with np.load(path) as saved:
        arrays = {name: saved[name] for name in saved.files}
    return exact_score(arrays["seq_ix"], arrays["step_in_seq"], arrays["targets"], arrays["predictions"]), arrays


def bootstrap_difference(baseline: dict[str, np.ndarray], candidate: dict[str, np.ndarray]) -> dict[str, object]:
    if not (np.array_equal(baseline["seq_ix"], candidate["seq_ix"]) and np.array_equal(baseline["step_in_seq"], candidate["step_in_seq"]) and np.array_equal(baseline["targets"], candidate["targets"])):
        raise ValueError("prediction artifacts are not row-aligned")
    sequences = np.unique(baseline["seq_ix"]); rng = np.random.default_rng(SEED)
    values = np.empty(BOOTSTRAPS, dtype=np.float64)
    for repeat in range(BOOTSTRAPS):
        sampled = rng.choice(sequences, size=len(sequences), replace=True)
        # GlobalAccumulator accepts independent 20k blocks; duplicate selections
        # get synthetic unique IDs while retaining original sequence rows.
        # Recompute globally over sampled blocks, rather than average per-block WP.
        seq = np.concatenate([np.full(np.sum(baseline["seq_ix"] == s), i, np.int32) for i, s in enumerate(sampled)])
        step = np.concatenate([baseline["step_in_seq"][baseline["seq_ix"] == s] for s in sampled])
        y = np.concatenate([baseline["targets"][baseline["seq_ix"] == s] for s in sampled])
        p0 = np.concatenate([baseline["predictions"][baseline["seq_ix"] == s] for s in sampled])
        p1 = np.concatenate([candidate["predictions"][candidate["seq_ix"] == s] for s in sampled])
        values[repeat] = exact_score(seq, step, y, p1)["weighted_pearson"] - exact_score(seq, step, y, p0)["weighted_pearson"]
    return {"repeats": BOOTSTRAPS, "mean_delta": float(values.mean()), "ci95": [float(x) for x in np.quantile(values, [.025, .975])], "probability_positive": float(np.mean(values > 0)), "values": values.tolist()}


# Historical experiment runners used this longer name.  Keep a single shared
# implementation instead of making experiments import one another.
bootstrap_global_difference = bootstrap_difference


def predict_model(model: CatBoostRegressor, raw: np.ndarray, feature_set: str, params: FeatureParameters) -> np.ndarray:
    return model.predict(transform(raw, feature_set, params)).astype(np.float32)


def independent_check(parquet: pq.ParquetFile, mapping: dict[int, int], manifest: dict[str, object], params: FeatureParameters, model_paths: dict[str, tuple[Path, Path]], selected: str, output: Path) -> dict[str, object]:
    output.mkdir(parents=True, exist_ok=True)
    excluded = set(manifest["train_sequence_ids"]) | set(manifest["dev_sequence_ids"])
    split = json.loads(Path(manifest["split"]).read_text(encoding="utf-8"))
    ids = [x for x in stable_order([int(x) for x in split["train"]], "f2-cycle2-independent") if x not in excluded][:64]
    if len(ids) != 64: raise ValueError("not enough train-role sequences for independent check")
    models = {}
    for name, paths in model_paths.items():
        models[name] = []
        for path in paths:
            model = CatBoostRegressor(); model.load_model(path); models[name].append(model)
    pred = {name: [] for name in models}; y=[]; seq=[]; step=[]
    for identifier in ids:
        value, raw, target = read_sequence(parquet, mapping[identifier]); y.append(target[WARMUP:]); seq.append(np.full(SEQUENCE_LENGTH-WARMUP, value, np.int32)); step.append(np.arange(WARMUP, SEQUENCE_LENGTH, dtype=np.int32))
        for name, pair in models.items(): pred[name].append(np.column_stack([predict_model(pair[side], raw, name, params) for side in range(2)])[WARMUP:])
    y=np.concatenate(y); seq=np.concatenate(seq); step=np.concatenate(step); report={"sequence_ids":ids,"role":"train only; excludes matrix train and dev","models":{}}
    for name, chunks in pred.items():
        prediction=np.concatenate(chunks); path=output/f"{name.lower()}_predictions.npz"; np.savez_compressed(path,seq_ix=seq,step_in_seq=step,targets=y,predictions=prediction,mask=np.ones(len(seq),bool)); score=exact_score(seq,step,y,prediction); report["models"][name]={"metrics":score,"prediction_artifact":str(path),"independent_rescore":artifact_score(path)[0]}
    dump_json(output/"independent_check.json",report); return report


def main() -> None:
    parser=argparse.ArgumentParser(); parser.add_argument("--matrix",type=Path,required=True); parser.add_argument("--output",type=Path,required=True); parser.add_argument("--independent-only",action="store_true"); args=parser.parse_args(); args.output.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((args.matrix/"experiment_manifest.json").read_text(encoding="utf-8")); parameter_raw=json.loads((args.matrix/"train_only_parameters.json").read_text(encoding="utf-8")); params=FeatureParameters(**{key:np.asarray(value,np.float32) for key,value in parameter_raw.items()})
    parquet=pq.ParquetFile(manifest["data"]); mapping=read_mapping(Path(manifest["mapping"])); train_ids=[int(x) for x in manifest["train_sequence_ids"]]; dev_ids=[int(x) for x in manifest["dev_sequence_ids"]]; steps=np.asarray(manifest["train_steps"],np.int64)
    dump_json(args.output/"experiment_manifest.json",{"source_matrix":str(args.matrix),"seed":SEED,"train_sequence_ids":train_ids,"dev_sequence_ids":dev_ids,"new_feature_sets":list(NEW_SETS),"protected_holdout_read":False,"independent_check":"64 new train-role sequences after selection"})
    records=[]; artifacts={"F0":args.matrix/"runs"/"hft-micro-feature-matrix-v2-catboost-f0"/"dev_predictions.npz","F2":args.matrix/"runs"/"hft-micro-feature-matrix-v2-catboost-f2"/"dev_predictions.npz"}
    models={"F0":(args.matrix/"runs"/"hft-micro-feature-matrix-v2-catboost-f0"/"model_t0.cbm",args.matrix/"runs"/"hft-micro-feature-matrix-v2-catboost-f0"/"model_t1.cbm"),"F2":(args.matrix/"runs"/"hft-micro-feature-matrix-v2-catboost-f2"/"model_t0.cbm",args.matrix/"runs"/"hft-micro-feature-matrix-v2-catboost-f2"/"model_t1.cbm")}
    if args.independent_only:
        compact=json.loads((args.output/"dev_comparison.json").read_text(encoding="utf-8"))["selected_compact"]
        run_dir=args.output/"runs"/f"hft-micro-f2-cycle2-catboost-{compact.lower()}"
        independent_check(parquet,mapping,manifest,params,{"F0":models["F0"],"F2":models["F2"],compact:(run_dir/"model_t0.cbm",run_dir/"model_t1.cbm")},compact,args.output/"independent")
        return
    for feature_set in NEW_SETS:
        run_id=f"hft-micro-f2-cycle2-catboost-{feature_set.lower()}"; run_dir=args.output/"runs"/run_id; metrics_path=run_dir/"metrics.json"
        if not metrics_path.exists():
            run_dir.mkdir(parents=True); data=materialize(parquet,mapping,train_ids,dev_ids,feature_set,params,steps); result=run_catboost(run_dir,data,feature_set,feature_schema(feature_set)); result.update({"experiment_id":run_id,"status":"completed","feature_set":feature_set,"feature_schema":feature_schema(feature_set),"feature_count":len(feature_schema(feature_set)),"train_rows":len(data.x_train),"dev_rows":len(data.x_dev),"preparation_seconds":data.prep_seconds,"seed":SEED,"train_only_parameters":params.serializable()}); dump_json(metrics_path,result); artifact_score(Path(result["prediction_artifact"])); del data
        metric=json.loads(metrics_path.read_text(encoding="utf-8")); artifacts[feature_set]=Path(metric["prediction_artifact"]); models[feature_set]=(run_dir/"model_t0.cbm",run_dir/"model_t1.cbm"); records.append(metric)
        with (args.output/"experiments.jsonl").open("a",encoding="utf-8") as stream: stream.write(json.dumps({"experiment_id":metric["experiment_id"],"status":"completed","feature_set":feature_set,"global_wp":metric["metrics"]["weighted_pearson"],"artifact":str(metrics_path)},sort_keys=True)+"\n")
    scores={}; arrays={}
    for name,path in artifacts.items(): scores[name],arrays[name]=artifact_score(path)
    bootstrap={name:bootstrap_difference(arrays["F0"],arrays[name]) for name in ("F2-PD","F2-P","F2-VT","F2")}
    compact=max(NEW_SETS,key=lambda name:float(scores[name]["weighted_pearson"]))
    dump_json(args.output/"dev_comparison.json",{"scores":scores,"bootstrap_vs_f0":bootstrap,"predeclared_selection_rule":"highest Global WP among F2-PD, F2-P, F2-VT","selected_compact":compact})
    independent_check(parquet,mapping,manifest,params,{"F0":models["F0"],"F2":models["F2"],compact:models[compact]},compact,args.output/"independent")


if __name__ == "__main__": main()
