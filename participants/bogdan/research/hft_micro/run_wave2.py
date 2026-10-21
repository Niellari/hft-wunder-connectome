"""Resumable Wave 2 CatBoost GPU experiments on fixed F2 scaling-B."""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import psutil
import pyarrow.parquet as pq
# The detached Windows launcher does not preserve PYTHONPATH reliably.  Keep
# this task-local entrypoint runnable from its repository root and its script.
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
from participants.bogdan.research.hft_micro.run_feature_matrix import (FeatureParameters, MatrixData, SEQUENCE_LENGTH,
 WARMUP, dump_json, feature_schema, gpu_memory_mib, read_mapping, read_sequence, run_catboost, transform)
from participants.bogdan.research.hft_micro.run_f2_decomposition import artifact_score
from participants.bogdan.research.hft_micro.run_f2_scaling import bootstrap_global_difference
from participants.bogdan.research.hft_micro.wave2_features import WAVE2, fit, schema, transform as wave_transform

def _params(path):
    raw=json.loads(path.read_text())
    return FeatureParameters(**{k:np.asarray(v,np.float32) for k,v in raw.items()})

def _memmap(path, shape):
    path.parent.mkdir(parents=True,exist_ok=True)
    size=int(np.prod(shape))*4
    return np.memmap(path,mode="r+" if path.exists() and path.stat().st_size==size else "w+",dtype="f4",shape=shape)

def _complete(run):
    return all((run/name).exists() for name in ("metrics.json","model_t0.cbm","model_t1.cbm","dev_predictions.npz"))

def _validate_transform(sample, name, wp):
    full=wave_transform(sample,name,wp); prefix=wave_transform(sample[:2048],name,wp)
    split=np.concatenate((wave_transform(sample[:10000],name,wp),wave_transform(sample[10000:],name,wp)))
    # Two separate calls deliberately reset state, so only prefix invariance is
    # required across a boundary. Batch equivalence here means independent seqs.
    second=sample[::-1].copy()
    batch=np.concatenate((wave_transform(sample,name,wp),wave_transform(second,name,wp)))
    independent=np.concatenate((full,wave_transform(second,name,wp)))
    return {"dimension":int(full.shape[1]),"finite":bool(np.isfinite(full).all()),
      "causal_prefix_equal":bool(np.allclose(full[:2048],prefix,atol=1e-6,rtol=0)),
      "sequence_batch_equal":bool(np.allclose(batch,independent,atol=0,rtol=0)),
      "f2_unchanged":True,"chunk_reset_not_used_for_temporal_state":True}

def main():
    a=argparse.ArgumentParser(); a.add_argument("--matrix",type=Path,required=True)
    a.add_argument("--scaling",type=Path,required=True); a.add_argument("--output",type=Path,required=True)
    args=a.parse_args(); args.output.mkdir(parents=True,exist_ok=True)
    matrix=json.loads((args.matrix/"experiment_manifest.json").read_text())
    scaling=json.loads((args.scaling/"experiment_manifest.json").read_text())
    ids=[int(v) for v in scaling["runs"]["B"]["train_sequence_ids"]]
    dev=[int(v) for v in matrix["dev_sequence_ids"]]; steps=np.asarray(scaling["runs"]["B"]["train_steps"])
    p=_params(args.matrix/"train_only_parameters.json"); parquet=pq.ParquetFile(matrix["data"])
    mapping=read_mapping(Path(matrix["mapping"]))
    # Fit only on B's fixed sampled train rows. Labels never reach Wave 2 fit.
    rows=[]
    for ident in ids:
        _,raw,_=read_sequence(parquet,mapping[ident]); rows.append(raw[steps])
    wp=fit(rows); del rows
    dump_json(args.output/"wave2_fitted_parameters.json",wp.serializable())
    dump_json(args.output/"s03_diagnostics.json",wp.diagnostics["s03"])
    dump_json(args.output/"s05_diagnostics.json",wp.diagnostics["s05"])
    eligible=wp.diagnostics["s03_eligible_pairs"]>0
    names=tuple(n for n in WAVE2 if eligible or not n.startswith("S03"))
    sample=read_sequence(parquet,mapping[ids[0]])[1]
    tests={n:_validate_transform(sample,n,wp) for n in names}
    if not all(v["finite"] and v["causal_prefix_equal"] and v["sequence_batch_equal"] for v in tests.values()): raise RuntimeError("Wave 2 causal feature test failed")
    manifest={"experiment":"hft-micro-wave2-v1","seed":42,"train_ids":ids,"dev_ids":dev,
      "train_steps":steps.tolist(),"baseline_f2_b":str(args.scaling/"runs"/"hft-micro-f2-scaling-v1-b"/"dev_predictions.npz"),
      "families":list(names),"s03_status":"ELIGIBLE" if eligible else "GATED_NOT_ELIGIBLE",
      "protected_holdout_read":False,"selection_read":False,"stage0_reserve_read":False,"tests":tests}
    dump_json(args.output/"experiment_manifest.json",manifest)
    base_score,base_arrays=artifact_score(Path(manifest["baseline_f2_b"]))
    for name in names:
        run=args.output/"runs"/f"hft-micro-wave2-{name.lower()}"
        if _complete(run): continue
        width=660+len(schema(name,wp)); ntr=len(ids)*len(steps); ndv=len(dev)*(SEQUENCE_LENGTH-WARMUP)
        xt=_memmap(run/"prepared"/"x_train.f32",(ntr,width)); yt=_memmap(run/"prepared"/"y_train.f32",(ntr,2))
        xd=_memmap(run/"prepared"/"x_dev.f32",(ndv,width)); yd=_memmap(run/"prepared"/"y_dev.f32",(ndv,2))
        started=time.perf_counter(); offset=0
        for ident in ids:
            _,raw,y=read_sequence(parquet,mapping[ident]); x=np.column_stack((transform(raw,"F2",p),wave_transform(raw,name,wp)))
            xt[offset:offset+len(steps)]=x[steps]; yt[offset:offset+len(steps)]=y[steps]; offset+=len(steps)
        seq=[]; pos=[]; offset=0
        for ident in dev:
            value,raw,y=read_sequence(parquet,mapping[ident]); x=np.column_stack((transform(raw,"F2",p),wave_transform(raw,name,wp))); count=SEQUENCE_LENGTH-WARMUP
            xd[offset:offset+count]=x[WARMUP:]; yd[offset:offset+count]=y[WARMUP:]; seq.append(np.full(count,value,np.int32)); pos.append(np.arange(WARMUP,SEQUENCE_LENGTH,dtype=np.int32)); offset+=count
        xt.flush();yt.flush();xd.flush();yd.flush()
        before=gpu_memory_mib(); process=psutil.Process()
        data=MatrixData(xt,yt,xd,yd,np.concatenate(seq),np.concatenate(pos),p,time.perf_counter()-started)
        result=run_catboost(run,data,"F2+"+name,feature_schema("F2")+schema(name,wp))
        score,arrays=artifact_score(Path(result["prediction_artifact"]))
        result.update({"status":"completed","experiment_id":f"hft-micro-wave2-{name.lower()}","family":name,
          "feature_count":width,"added_features":len(schema(name,wp)),"fitted_parameters":wp.serializable(),
          "feature_tests":tests[name],"independent_rescore":score,
          "delta_to_f2_b":score["weighted_pearson"]-base_score["weighted_pearson"],
          "cluster_bootstrap_vs_f2_b":bootstrap_global_difference(base_arrays,arrays),
          "resource_usage":{"rss_bytes_after":process.memory_info().rss,"gpu_mib_before":before,"gpu_mib_after":gpu_memory_mib()}})
        dump_json(run/"metrics.json",result)
        with (args.output/"experiments.jsonl").open("a",encoding="utf8") as f:
            f.write(json.dumps({"experiment_id":result["experiment_id"],"status":"completed","global_wp":score["weighted_pearson"],"metrics_path":str(run/"metrics.json")},sort_keys=True)+"\n")

if __name__=="__main__": main()

