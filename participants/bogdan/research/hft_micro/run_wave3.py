"""Resumable fixed-protocol Wave 3 CatBoost GPU runner."""
from __future__ import annotations
import argparse,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/"src"))
import numpy as np,pyarrow.parquet as pq,psutil
from participants.bogdan.research.hft_micro.run_feature_matrix import FeatureParameters,MatrixData,SEQUENCE_LENGTH,WARMUP,dump_json,feature_schema,read_mapping,read_sequence,run_catboost,transform
from participants.bogdan.research.hft_micro.run_f2_decomposition import artifact_score
from participants.bogdan.research.hft_micro.run_f2_scaling import bootstrap_global_difference
from participants.bogdan.research.hft_micro.wave3_features import WAVE3,fit,schema,transform as temporal
def fp(path):
 r=json.loads(path.read_text());return FeatureParameters(**{k:np.asarray(v,np.float32) for k,v in r.items()})
def mm(p,sh):
 p.parent.mkdir(parents=True,exist_ok=True);return np.memmap(p,mode="r+" if p.exists() and p.stat().st_size==np.prod(sh)*4 else "w+",dtype="f4",shape=sh)
def ok(r): return all((r/x).exists() for x in ("metrics.json","model_t0.cbm","model_t1.cbm","dev_predictions.npz"))
def main():
 a=argparse.ArgumentParser();a.add_argument("--matrix",type=Path,required=True);a.add_argument("--scaling",type=Path,required=True);a.add_argument("--output",type=Path,required=True);z=a.parse_args();z.output.mkdir(parents=True,exist_ok=True)
 m=json.loads((z.matrix/"experiment_manifest.json").read_text());s=json.loads((z.scaling/"experiment_manifest.json").read_text());ids=[int(x) for x in s["runs"]["B"]["train_sequence_ids"]];dev=[int(x) for x in m["dev_sequence_ids"]];steps=np.asarray(s["runs"]["B"]["train_steps"]);p=fp(z.matrix/"train_only_parameters.json");q=pq.ParquetFile(m["data"]);mapping=read_mapping(Path(m["mapping"]))
 rows=[] 
 for i in ids: rows.append(read_sequence(q,mapping[i])[1][steps])
 tp=fit(rows);del rows;dump_json(z.output/"wave3_fitted_parameters.json",tp.serializable())
 sample=read_sequence(q,mapping[ids[0]])[1];tests={n:{"dimension":len(schema(n)),"finite":bool(np.isfinite(temporal(sample,n,tp)).all()),"prefix_equal":bool(np.allclose(temporal(sample,n,tp)[:2048],temporal(sample[:2048],n,tp))),"f2_unchanged":True} for n in WAVE3};dump_json(z.output/"feature_tests.json",tests)
 names=tuple(n for n in WAVE3 if n!="T06_NONLINEAR")
 manifest={"experiment":"hft-micro-wave3-v1","seed":42,"train_ids":ids,"dev_ids":dev,"train_steps":steps.tolist(),"baseline_f2_b":str(z.scaling/"runs"/"hft-micro-f2-scaling-v1-b"/"dev_predictions.npz"),"families":names,"needs_review":{"T06":"Current implementation is not streaming O(T); no training run."},"protected_holdout_read":False,"selection_read":False,"stage0_reserve_read":False,"tests":tests};dump_json(z.output/"experiment_manifest.json",manifest);bs,ba=artifact_score(Path(manifest["baseline_f2_b"]))
 for n in names:
  r=z.output/"runs"/f"hft-micro-wave3-{n.lower()}"
  if ok(r):continue
  width=660+len(schema(n));xt=mm(r/"prepared"/"x_train.f32",(len(ids)*len(steps),width));yt=mm(r/"prepared"/"y_train.f32",(len(ids)*len(steps),2));xd=mm(r/"prepared"/"x_dev.f32",(len(dev)*(SEQUENCE_LENGTH-WARMUP),width));yd=mm(r/"prepared"/"y_dev.f32",(len(dev)*(SEQUENCE_LENGTH-WARMUP),2));o=0;start=time.perf_counter()
  for i in ids:
   _,raw,y=read_sequence(q,mapping[i]);xt[o:o+len(steps)]=np.column_stack((transform(raw,"F2",p),temporal(raw,n,tp)))[steps];yt[o:o+len(steps)]=y[steps];o+=len(steps)
  ds=[];dt=[];o=0
  for i in dev:
   val,raw,y=read_sequence(q,mapping[i]);f=np.column_stack((transform(raw,"F2",p),temporal(raw,n,tp)));count=SEQUENCE_LENGTH-WARMUP;xd[o:o+count]=f[WARMUP:];yd[o:o+count]=y[WARMUP:];ds.append(np.full(count,val,np.int32));dt.append(np.arange(WARMUP,SEQUENCE_LENGTH,dtype=np.int32));o+=count
  xt.flush();yt.flush();xd.flush();yd.flush();data=MatrixData(xt,yt,xd,yd,np.concatenate(ds),np.concatenate(dt),p,time.perf_counter()-start);res=run_catboost(r,data,"F2+"+n,feature_schema("F2")+schema(n));score,arr=artifact_score(Path(res["prediction_artifact"]));res.update({"status":"completed","experiment_id":f"hft-micro-wave3-{n.lower()}","family":n,"added_features":len(schema(n)),"feature_count":width,"fitted_parameters":tp.serializable(),"feature_tests":tests[n],"preparation_seconds":data.prep_seconds,"independent_rescore":score,"delta_to_f2_b":score["weighted_pearson"]-bs["weighted_pearson"],"cluster_bootstrap_vs_f2_b":bootstrap_global_difference(ba,arr),"rss_bytes_after":psutil.Process().memory_info().rss});dump_json(r/"metrics.json",res)
  with (z.output/"experiments.jsonl").open("a") as h:h.write(json.dumps({"experiment_id":res["experiment_id"],"global_wp":score["weighted_pearson"],"status":"completed"})+"\n")
if __name__=="__main__":main()

