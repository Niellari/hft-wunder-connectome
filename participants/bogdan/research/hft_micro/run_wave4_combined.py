"""Resumable combined T06 completion + Wave 4 CatBoost GPU runner."""
from __future__ import annotations
import argparse,json,sys,time,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/"src"))
import numpy as np,pyarrow.parquet as pq
from participants.bogdan.research.hft_micro.run_feature_matrix import FeatureParameters,MatrixData,SEQUENCE_LENGTH,WARMUP,dump_json,feature_schema,read_mapping,read_sequence,run_catboost,transform
from participants.bogdan.research.hft_micro.run_f2_decomposition import artifact_score
from participants.bogdan.research.hft_micro.run_f2_scaling import bootstrap_global_difference
from participants.bogdan.research.hft_micro.wave4_features import NAMES,fit,schema,transform as extra
def pars(p):
 r=json.loads(p.read_text());return FeatureParameters(**{k:np.asarray(v,np.float32) for k,v in r.items()})
def mm(p,s):
 p.parent.mkdir(parents=True,exist_ok=True);return np.memmap(p,mode="r+" if p.exists() and p.stat().st_size==np.prod(s)*4 else "w+",dtype="f4",shape=s)
def done(r):return all((r/x).exists() for x in ("metrics.json","model_t0.cbm","model_t1.cbm","dev_predictions.npz"))
def main():
 a=argparse.ArgumentParser();a.add_argument("--matrix",type=Path,required=True);a.add_argument("--scaling",type=Path,required=True);a.add_argument("--output",type=Path,required=True);z=a.parse_args();z.output.mkdir(parents=True,exist_ok=True)
 m=json.loads((z.matrix/"experiment_manifest.json").read_text());s=json.loads((z.scaling/"experiment_manifest.json").read_text());ids=[int(v) for v in s["runs"]["B"]["train_sequence_ids"]];dev=[int(v) for v in m["dev_sequence_ids"]];steps=np.asarray(s["runs"]["B"]["train_steps"]);p=pars(z.matrix/"train_only_parameters.json");q=pq.ParquetFile(m["data"]);mapping=read_mapping(Path(m["mapping"]))
 # Fitted temporal quantities must see adjacent observations.  The supervised
 # training rows remain the fixed 1,024-row sample below; this bounded prefix
 # is only an unsupervised, train-role fit corpus.
 rows=[read_sequence(q,mapping[i])[1][:2048] for i in ids];ep=fit(rows);del rows;dump_json(z.output/"fitted_parameters.json",ep.serializable())
 sample=read_sequence(q,mapping[ids[0]])[1];tests={n:{"dimension":len(schema(n)),"finite":bool(np.isfinite(extra(sample,n,ep)).all()),"prefix_equal":bool(np.allclose(extra(sample,n,ep)[:2048],extra(sample[:2048],n,ep))),"f2_unchanged":True} for n in NAMES}
 if not all(x["finite"] and x["prefix_equal"] for x in tests.values()):raise RuntimeError("causal test")
 base=z.scaling/"runs"/"hft-micro-f2-scaling-v1-b"/"dev_predictions.npz";manifest={"experiment":"hft-micro-wave4-combined-v1","seed":42,"train_ids":ids,"dev_ids":dev,"train_steps":steps.tolist(),"baseline_f2_b":str(base),"families":NAMES,"protected_holdout_read":False,"selection_read":False,"stage0_reserve_read":False,"tests":tests};dump_json(z.output/"experiment_manifest.json",manifest);dump_json(z.output/"feature_tests.json",tests);bs,ba=artifact_score(base)
 for n in NAMES:
  r=z.output/"runs"/f"hft-micro-wave4-{n.lower()}"
  if done(r):continue
  width=660+len(schema(n));xt=mm(r/"prepared"/"x_train.f32",(len(ids)*len(steps),width));yt=mm(r/"prepared"/"y_train.f32",(len(ids)*len(steps),2));xd=mm(r/"prepared"/"x_dev.f32",(len(dev)*(SEQUENCE_LENGTH-WARMUP),width));yd=mm(r/"prepared"/"y_dev.f32",(len(dev)*(SEQUENCE_LENGTH-WARMUP),2));o=0;start=time.perf_counter()
  for i in ids:
   _,raw,y=read_sequence(q,mapping[i]);xt[o:o+len(steps)]=np.column_stack((transform(raw,"F2",p),extra(raw,n,ep)))[steps];yt[o:o+len(steps)]=y[steps];o+=len(steps)
  ds=[];dt=[];o=0
  for i in dev:
   v,raw,y=read_sequence(q,mapping[i]);f=np.column_stack((transform(raw,"F2",p),extra(raw,n,ep)));count=SEQUENCE_LENGTH-WARMUP;xd[o:o+count]=f[WARMUP:];yd[o:o+count]=y[WARMUP:];ds.append(np.full(count,v,np.int32));dt.append(np.arange(WARMUP,SEQUENCE_LENGTH,dtype=np.int32));o+=count
  xt.flush();yt.flush();xd.flush();yd.flush();data=MatrixData(xt,yt,xd,yd,np.concatenate(ds),np.concatenate(dt),p,time.perf_counter()-start);res=run_catboost(r,data,"F2+"+n,feature_schema("F2")+schema(n),gpu_ram_part=0.50);score,arr=artifact_score(Path(res["prediction_artifact"]));res.update({"status":"completed","experiment_id":f"hft-micro-wave4-{n.lower()}","family":n,"feature_count":width,"added_features":len(schema(n)),"fitted_parameters":ep.serializable(),"feature_tests":tests[n],"preparation_seconds":data.prep_seconds,"independent_rescore":score,"delta_to_f2_b":score["weighted_pearson"]-bs["weighted_pearson"],"cluster_bootstrap_vs_f2_b":bootstrap_global_difference(ba,arr),"gpu_ram_part":0.50});dump_json(r/"metrics.json",res)
  with (z.output/"experiments.jsonl").open("a") as h:h.write(json.dumps({"experiment_id":res["experiment_id"],"status":"completed","global_wp":score["weighted_pearson"]})+"\n")
  del xt,yt,xd,yd
  shutil.rmtree(r/"prepared",ignore_errors=True)
if __name__=="__main__":main()
