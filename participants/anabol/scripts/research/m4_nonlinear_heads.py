"""Nested M4 residual-head comparison on frozen H15 predictions."""
from __future__ import annotations
import argparse,csv,gc,hashlib,importlib.util,json,os,resource,sys,time,warnings
for _thread_var in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS"):
 os.environ[_thread_var]="1"
from datetime import datetime,timezone
from pathlib import Path
import numpy as np, psutil, pyarrow as pa, pyarrow.parquet as pq, yaml
from threadpoolctl import threadpool_limits
from catboost import CatBoostRegressor
from scipy.optimize import minimize
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import SplineTransformer,StandardScaler

ROOT=Path(__file__).resolve().parents[4]
DEFAULT_CONFIG=ROOT/"participants/anabol/notebooks/configs/training/m4_nonlinear_heads.yaml"
M1_PATH=ROOT/"participants/anabol/scripts/research/m1_target_heads.py"
M3_PATH=ROOT/"participants/anabol/scripts/research/m3_predictability_heads.py"
FAMILIES=("gam","catboost","mlp","moe","rbf")
def module(name,path):
 s=importlib.util.spec_from_file_location(name,path); m=importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
M1=module("m4_m1",M1_PATH); M3=module("m4_m3",M3_PATH)
def sha(p):
 h=hashlib.sha256()
 with Path(p).open("rb") as f:
  for b in iter(lambda:f.read(8<<20),b""): h.update(b)
 return h.hexdigest()
def rss_peak():
 n=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
 return int(n if sys.platform=="darwin" else n*1024)
def rss_current():
 return int(psutil.Process().memory_info().rss)
def rss_snapshot():
 return {"rss_current_bytes":rss_current(),"rss_peak_bytes":rss_peak()}
def check(t,lim,meta=None,stage=None):
 current,peak=rss_current(),rss_peak()
 if meta is not None: meta.setdefault("stage_log",[]).append({"stage":stage,"elapsed_seconds":time.perf_counter()-t,"rss_current_bytes":current,"rss_peak_bytes":peak})
 if time.perf_counter()-t>lim["wall_hours"]*3600: raise TimeoutError("wall_time_cap")
 if max(current,peak)>lim["rss_gib"]*1024**3: raise MemoryError("rss_cap")
def oof_output_allowed(status):
 return status=="completed"
def write_csv(p,rows):
 if rows:
  with Path(p).open("w",newline="") as f:
   w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
def append_csv(p,rows):
 if rows:
  exists=Path(p).exists()
  with Path(p).open("a",newline="") as f:
   w=csv.DictWriter(f,fieldnames=list(rows[0]))
   if not exists: w.writeheader()
   w.writerows(rows)
def moe_fit(x,y,w,seed,cfg):
 rng=np.random.default_rng(seed); n,d=x.shape; z=rng.normal(0,1e-3,6+2*(d+1)); xe=np.c_[x[:,:2],np.ones(n)]; w=w/w.sum()
 def fg(z):
  e=z[:6].reshape(2,3); g=z[6:].reshape(2,d+1)
  l=np.c_[x@g[:,:d].T+g[:,d],np.zeros(n)]; l-=l.max(1,keepdims=True); q=np.exp(l); q/=q.sum(1,keepdims=True)
  ex=np.c_[xe@e[0],xe@e[1],np.zeros(n)]; pred=(q*ex).sum(1); err=pred-y
  loss=np.sum(w*err**2)+cfg["lambda_E"]*.5*np.sum(e**2)+cfg["lambda_G"]*.5*np.sum(g[:,:d]**2)
  dp=2*w*err
  de=np.vstack([xe.T@(dp*q[:,j]) for j in range(2)]).ravel()+cfg["lambda_E"]*e.ravel()
  dl=dp[:,None]*q*(ex-pred[:,None]); dg=np.c_[dl[:,:2].T@x+cfg["lambda_G"]*g[:,:d],dl[:,:2].sum(0)]
  return loss,np.r_[de,dg.ravel()]
 r=minimize(fg,z,jac=True,method="L-BFGS-B",options={"maxiter":cfg["max_iter"],"ftol":cfg["ftol"],"gtol":cfg["gtol"]})
 if not np.isfinite(r.x).all() or not np.isfinite(r.fun): raise FloatingPointError("MoE nonfinite")
 return {"family":"moe","e":r.x[:6].reshape(2,3),"g":r.x[6:].reshape(2,d+1),
         "success":bool(r.success),"message":str(r.message),"iterations":int(r.nit),"loss":float(r.fun)}
def fit(f,x,y,w,seed,target,cfg):
 mc=cfg["models"][f]
 if f=="gam":
  sp=SplineTransformer(knots=mc["knots"],n_knots=mc["n_knots"],degree=mc["degree"],extrapolation=mc["extrapolation"],include_bias=mc["include_bias"]).fit(x[:,:16])
  z=np.c_[sp.transform(x[:,:16]),x[:,16:],x[:,[target]]*x[:,[2,3,4,5]]]
  return {"family":f,"target":target,"sp":sp,"m":Ridge(alpha=mc["ridge_alpha"],fit_intercept=True).fit(z,y,sample_weight=w)}
 if f=="catboost":
  m=CatBoostRegressor(loss_function=mc["loss_function"],iterations=mc["iterations"],depth=mc["depth"],learning_rate=mc["learning_rate"],l2_leaf_reg=mc["l2_leaf_reg"],thread_count=mc["thread_count"],random_seed=seed,verbose=False,allow_writing_files=False).fit(x,y,sample_weight=w)
  return {"family":f,"m":m}
 if f=="mlp":
  draws=np.random.default_rng(seed).choice(len(x),len(x),replace=True,p=w/w.sum())
  m=MLPRegressor(hidden_layer_sizes=tuple(mc["hidden_layer_sizes"]),activation=mc["activation"],solver=mc["solver"],alpha=mc["alpha"],batch_size=mc["batch_size"],max_iter=mc["max_iter"],early_stopping=mc["early_stopping"],random_state=seed)
  with warnings.catch_warnings(record=True) as ww:
   warnings.simplefilter("always"); m.fit(x[draws],y[draws])
  return {"family":f,"m":m,"draws":len(draws),"unique":len(np.unique(draws)),"ess":float(w.sum()**2/(w@w)),"warnings":[str(v.message) for v in ww],"loss":float(m.loss_)}
 if f=="moe": return moe_fit(x,y,w,seed,mc)
 if f=="rbf":
  nm=Nystroem(kernel=mc["kernel"],n_components=mc["n_components"],gamma=mc["gamma"],random_state=seed).fit(x)
  return {"family":f,"nm":nm,"m":Ridge(alpha=mc["ridge_alpha"],fit_intercept=True).fit(nm.transform(x),y,sample_weight=w)}
def predict(m,x):
 f=m["family"]
 if f=="gam": return m["m"].predict(np.c_[m["sp"].transform(x[:,:16]),x[:,16:],x[:,[m["target"]]]*x[:,[2,3,4,5]]])
 if f=="moe":
  l=np.c_[x@m["g"][:,:x.shape[1]].T+m["g"][:,x.shape[1]],np.zeros(len(x))]; l-=l.max(1,keepdims=True); q=np.exp(l); q/=q.sum(1,keepdims=True)
  ex=np.c_[x[:,:2]@m["e"][0,:2]+m["e"][0,2],x[:,:2]@m["e"][1,:2]+m["e"][1,2],np.zeros(len(x))]
  return (q*ex).sum(1)
 if f=="rbf": return m["m"].predict(m["nm"].transform(x))
 return m["m"].predict(x)
def prep(prefix,data,train_batches,sample,evalrows,chunk=65536):
 scales=M3.fit_rms(prefix,train_batches)
 positions=np.arange(len(data["_ids"]),dtype=np.int32)
 all_features=M3.prefix_features(prefix,positions,scales)
 feat=all_features[train_batches]
 med=np.nanmedian(feat,axis=0); med[~np.isfinite(med)]=0
 miss=~np.isfinite(feat); bp={int(s):i for i,s in enumerate(data["_ids"])}
 def raw(rows):
  z=np.empty((len(rows),30),dtype=np.float64)
  for lo in range(0,len(rows),chunk):
   rr=rows[lo:lo+chunk]; positions=np.fromiter((bp[int(data["seq_ix"][r])] for r in rr),dtype=np.int32,count=len(rr))
   f=all_features[positions]; bad=~np.isfinite(f); f=np.where(bad,med,f)
   z[lo:lo+len(rr),:16]=np.c_[np.clip(data["p"][rr],-2,2),f]; z[lo:lo+len(rr),16:]=bad.astype(np.float64)
  return z
 tr=raw(sample); sc=StandardScaler().fit(tr[:,:16]); tr[:,:16]=sc.transform(tr[:,:16])
 def eval_chunks():
  for lo in range(0,len(evalrows),chunk):
   rows=evalrows[lo:lo+chunk]; x=raw(rows); x[:,:16]=sc.transform(x[:,:16]); yield lo,x.astype(np.float32)
 meta={"prefix_rms_scales":scales.tolist(),"train_prefix_medians":med.tolist(),"train_missing_counts":miss.sum(0).astype(int).tolist(),"continuous_mean":sc.mean_.tolist(),"continuous_scale":sc.scale_.tolist()}
 return tr.astype(np.float32),eval_chunks,meta

def sampling(data,batches,seed,kmax,manifest_path):
 rng=np.random.default_rng(seed)
 counts=[int(np.count_nonzero(data["fit"][data["_starts"][b]:data["_ends"][b]])) for b in batches]
 total=sum(min(kmax,n) for n in counts); selected=np.empty(total,dtype=np.int64); pis=np.empty(total,dtype=np.float64)
 exists=Path(manifest_path).exists(); offset=0
 with Path(manifest_path).open("a",newline="") as f:
  writer=csv.writer(f)
  if not exists: writer.writerow(["context_seed","row_index","seq_ix","step_in_seq","n_eligible","k","inclusion_probability","fit_weight_t0","fit_weight_t1"])
  for b,n in zip(batches,counts):
   lo,hi=data["_starts"][b],data["_ends"][b]; rr=np.flatnonzero(data["fit"][lo:hi])+lo
   k=min(kmax,n); take=np.sort(rng.choice(rr,k,replace=False)); pi=k/n
   selected[offset:offset+k]=take; pis[offset:offset+k]=pi; offset+=k
   writer.writerows((seed,int(r),int(data["seq_ix"][r]),int(data["step_in_seq"][r]),n,k,pi,
                     float(abs(np.clip(data["y"][r,0],-2,2))/pi),
                     float(abs(np.clip(data["y"][r,1],-2,2))/pi)) for r in take)
 return selected,pis

def main_run(cfgpath):
 cfg=yaml.safe_load(Path(cfgpath).read_text()); paths={k:(ROOT/v).resolve() for k,v in cfg["data"].items()}
 out=paths["output"]
 if out.exists(): raise FileExistsError(f"refusing overwrite: {out}")
 start=time.perf_counter(); limits=cfg["limits"]; alphas=tuple(cfg["experiment"]["alphas"]); chunk=cfg["experiment"]["evaluation_chunk_rows"]
 for k in ("nested_manifest","prediction_cache","valid","h15_summary","m3_summary","m1_split_manifest","m3_selected_oof"):
  if not paths[k].is_file(): raise FileNotFoundError(paths[k])
 hashes={k:sha(v) for k,v in {"cache":paths["prediction_cache"],"manifest":paths["nested_manifest"],"m1_manifest":paths["m1_split_manifest"],"valid":paths["valid"],"h15_summary":paths["h15_summary"],"m3_summary":paths["m3_summary"],"m3_selected_oof":paths["m3_selected_oof"],"runner":Path(__file__),"m1":M1_PATH,"m3":M3_PATH,"config":cfgpath}.items()}
 h15=json.loads(paths["h15_summary"].read_text()); m3=json.loads(paths["m3_summary"].read_text())
 if h15["input_hashes"]["valid_sha256"] != hashes["valid"]: raise ValueError("VALID differs from frozen H15 input")
 if h15["input_hashes"]["model_sha256"] != cfg["data"]["expected_base_model_sha256"]: raise ValueError("frozen H15 model hash mismatch")
 m3_input=m3["input"]
 if m3_input["sha256"]["prediction_cache"] != hashes["cache"]: raise ValueError("cache differs from M3 input")
 if m3_input["sha256"]["h15_summary"] != hashes["h15_summary"]: raise ValueError("H15 summary differs from M3 input")
 if m3_input["base_model_sha256"] != cfg["data"]["expected_base_model_sha256"]: raise ValueError("M3 base model hash mismatch")
 if m3_input["sha256"]["m1_split_manifest"] != hashes["m1_manifest"]: raise ValueError("M1 manifest differs from recorded M3 input")
 with paths["nested_manifest"].open(newline="") as a, paths["m1_split_manifest"].open(newline="") as b:
  if list(csv.reader(a)) != list(csv.reader(b)): raise ValueError("M3 nested manifest records differ from recorded M1 source")
 data=M1.load_rows(paths["prediction_cache"]); ids,starts,ends=M3.batch_slices(data["seq_ix"]); data["_ids"]=ids; data["_starts"]=starts; data["_ends"]=ends
 bp={int(s):i for i,s in enumerate(ids)}; rb=np.fromiter((bp[int(s)] for s in data["seq_ix"]),dtype=np.int32,count=len(data["seq_ix"]))
 if len(ids)!=1873 or len(data["y"])!=3528273 or data["fit"].sum()!=3528086: raise ValueError("H15 coverage mismatch")
 prefix=M3.read_prefix_state(paths["valid"],ids); splits=M3.load_cv_manifest(paths["nested_manifest"],ids,cfg["experiment"]["outer_folds"],cfg["experiment"]["inner_folds"])
 selected_table=pq.read_table(paths["m3_selected_oof"],columns=["seq_ix","step_in_seq","target_t0","target_t1","selected_t0","selected_t1"])
 selected={name:selected_table[name].to_numpy() for name in selected_table.column_names}
 if not np.array_equal(selected["seq_ix"],data["seq_ix"]) or not np.array_equal(selected["step_in_seq"],data["step_in_seq"]): raise ValueError("M3 selected OOF row IDs differ from H15 cache")
 if not np.isfinite(selected["selected_t0"]).all() or not np.isfinite(selected["selected_t1"]).all(): raise ValueError("M3 selected OOF contains nonfinite predictions")
 if not np.array_equal(selected["target_t0"],data["y"][:,0]) or not np.array_equal(selected["target_t1"],data["y"][:,1]): raise ValueError("M3 selected OOF targets differ from cache")
 out.mkdir(parents=True)
 base=np.clip(data["p"],-2,2).astype(float); preds={f:np.full((len(base),2),np.nan,dtype=np.float32) for f in FAMILIES}
 meta={"experiment":"M4","status":"running","started_utc":datetime.now(timezone.utc).isoformat(),"input_sha256":hashes,"cache_rows":len(base),"sequence_count":len(ids),"limits":limits,"fits_attempted":0,"fits_completed":0,"current_fit":None,"fit_log":[],"alpha_scores":[],"selected_alpha":[]}
 (out/"run_manifest.json").write_text(json.dumps(meta,indent=2))
 threadpool_limits(limits=1)
 try:
  for of,outer in splits.items():
   fold_samples={}
   for inf,inner in enumerate(outer["inner"]):
    seed_sample=cfg["experiment"]["seed"]+1000*of+inf
    sm,pis=sampling(data,inner["train"],seed_sample,cfg["experiment"]["sample_rows_per_sequence"],out/"sampling_manifest.csv")
    fold_samples[inf]=(sm,pis)
   context=99
   sm,pis=sampling(data,outer["train"],cfg["experiment"]["seed"]+1000*of+context,cfg["experiment"]["sample_rows_per_sequence"],out/"sampling_manifest.csv")
   fold_samples[context]=(sm,pis)
   check(start,limits,meta,f"sample_cache_outer_{of}")
   for fam_id,fam in enumerate(FAMILIES):
    inner_scores=[]
    for inf,inner in enumerate(outer["inner"]):
     check(start,limits,meta,f"before_inner_transform_{of}_{inf}")
     sm,pis=fold_samples[inf]
     vr=np.flatnonzero(np.isin(rb,inner["validation"])&data["fit"])
     xt,eval_chunks,prepmeta=prep(prefix,data,inner["train"],sm,vr,cfg["experiment"]["transform_chunk_rows"])
     check(start,limits,meta,f"after_inner_transform_{of}_{inf}")
     inner_delta=np.empty((len(vr),2),dtype=np.float32)
     for target in range(2):
      check(start,limits,meta,f"before_inner_fit_{of}_{inf}_{fam_id}_{target}")
      seed=cfg["experiment"]["seed"]+10000*of+100*inf+10*fam_id+target
      yt=np.clip(data["y"][sm,target],-2,2)
      residual=yt-base[sm,target]
      weights=np.abs(yt)/pis
      meta["fits_attempted"]+=1
      meta["current_fit"]={"family":fam,"outer_fold":of,"inner_fold":inf,"target":target,"seed":seed,"status":"started"}
      (out/"run_manifest.json").write_text(json.dumps(meta,indent=2))
      fit_started=time.perf_counter()
      model=fit(fam,xt,residual,weights,seed,target,cfg)
      meta["fits_completed"]+=1
      delta=np.empty(len(vr),dtype=np.float32)
      check(start,limits,meta,f"after_inner_fit_{of}_{inf}_{fam_id}_{target}")
      for lo,xv in eval_chunks():
       delta[lo:lo+len(xv)]=predict(model,xv)
       check(start,limits,meta,f"inner_eval_{of}_{inf}_{fam_id}_{target}_{lo}")
      if not np.isfinite(delta).all(): raise FloatingPointError(f"{fam} nonfinite validation output")
      inner_delta[:,target]=delta
      meta["current_fit"]={"family":fam,"outer_fold":of,"inner_fold":inf,"target":target,"seed":seed,"status":"completed"}
      meta["fit_log"].append({"family":fam,"outer_fold":of,"inner_fold":inf,"target":target,"seed":seed,"runtime_seconds":time.perf_counter()-fit_started,**rss_snapshot(),"transform":prepmeta,"estimator":{k:v for k,v in model.items() if k not in {"m","sp","nm","e","g"}}})
      (out/"run_manifest.json").write_text(json.dumps(meta,indent=2))
      del model,delta
     scores={}
     for alpha in alphas:
      pp=np.clip(base[vr]+alpha*inner_delta,-2,2)
      scores[str(alpha)]=[M1.weighted_pearson(data["y"][vr,t],pp[:,t]) for t in range(2)]
     inner_scores.append(scores)
     meta["alpha_scores"].append({"family":fam,"outer_fold":of,"inner_fold":inf,"scores":scores})
     del xt,eval_chunks,inner_delta
    means={alpha:np.mean([np.mean([*map(float,row[str(alpha)])]) for row in inner_scores]) for alpha in alphas}
    alpha=min(means,key=lambda value:(-means[value],value))
    meta["selected_alpha"].append({"family":fam,"outer_fold":of,"alpha":alpha,"inner_mean":means})
    context=99
    sm,pis=fold_samples[context]
    ev=np.flatnonzero(np.isin(rb,outer["test"])&data["fit"])
    xt,eval_chunks,prepmeta=prep(prefix,data,outer["train"],sm,ev,cfg["experiment"]["transform_chunk_rows"])
    check(start,limits,meta,f"after_outer_transform_{of}_{fam_id}")
    outer_delta=np.empty((len(ev),2),dtype=np.float32)
    for target in range(2):
     check(start,limits,meta,f"before_outer_fit_{of}_{fam_id}_{target}")
     seed=cfg["experiment"]["seed"]+10000*of+100*context+10*fam_id+target
     yt=np.clip(data["y"][sm,target],-2,2)
     residual=yt-base[sm,target]
     weights=np.abs(yt)/pis
     meta["fits_attempted"]+=1
     meta["current_fit"]={"family":fam,"outer_fold":of,"role":"outer_refit","target":target,"seed":seed,"status":"started"}
     (out/"run_manifest.json").write_text(json.dumps(meta,indent=2))
     fit_started=time.perf_counter()
     model=fit(fam,xt,residual,weights,seed,target,cfg)
     meta["fits_completed"]+=1
     check(start,limits,meta,f"after_outer_fit_{of}_{fam_id}_{target}")
     for lo,xv in eval_chunks():
      outer_delta[lo:lo+len(xv),target]=predict(model,xv)
      check(start,limits,meta,f"outer_eval_{of}_{fam_id}_{target}_{lo}")
     if not np.isfinite(outer_delta[:,target]).all(): raise FloatingPointError(f"{fam} nonfinite outer prediction")
     meta["current_fit"]={"family":fam,"outer_fold":of,"role":"outer_refit","target":target,"seed":seed,"status":"completed"}
     meta["fit_log"].append({"family":fam,"outer_fold":of,"role":"outer_refit","target":target,"seed":seed,"runtime_seconds":time.perf_counter()-fit_started,**rss_snapshot(),"transform":prepmeta,"estimator":{k:v for k,v in model.items() if k not in {"m","sp","nm","e","g"}}})
     (out/"run_manifest.json").write_text(json.dumps(meta,indent=2))
     del model
    base_rows=base[ev]
    if base_rows.shape!=outer_delta.shape: raise ValueError(f"outer base/delta shape mismatch: {base_rows.shape} != {outer_delta.shape}")
    outer_prediction=np.clip(base_rows+alpha*outer_delta,-2,2)
    assert outer_prediction.shape==preds[fam][ev].shape
    preds[fam][ev]=outer_prediction
    del xt,eval_chunks,outer_delta
   del fold_samples,sm,pis
   gc.collect()
   check(start,limits,meta,f"after_outer_fold_{of}")
   meta["completed_outer_fold"]=of
   (out/"run_manifest.json").write_text(json.dumps(meta,indent=2))
  if meta["fits_attempted"]!=limits["max_fits"] or meta["fits_completed"]!=limits["max_fits"]: raise RuntimeError(f"expected {limits['max_fits']} fits, got started={meta['fits_attempted']} completed={meta['fits_completed']}")
  meta["status"]="completed"; meta["limit_status"]="within_limits"
 except (TimeoutError,MemoryError) as exc:
  meta["status"]="incomplete"; meta["limit_status"]=str(exc); meta["failure"]=repr(exc)
 except Exception as exc:
  meta["status"]="invalid"; meta["failure"]=repr(exc)
 meta["elapsed_seconds"]=time.perf_counter()-start; meta.update(rss_snapshot())
 if not oof_output_allowed(meta["status"]):
  meta["oof_predictions_written"]=False; meta["output_sha256"]={}
  meta["created_utc"]=datetime.now(timezone.utc).isoformat()
  del preds,data,selected_table,selected,prefix,splits,rb,base
  gc.collect()
  (out/"run_manifest.json").write_text(json.dumps(meta,indent=2)); return out
 assert oof_output_allowed(meta["status"])
 # Preserve row 99 as frozen base for official full score.
 for f in FAMILIES: preds[f][~data["fit"]]=base[~data["fit"]]
 table=pa.table({"seq_ix":data["seq_ix"],"step_in_seq":data["step_in_seq"],"y0":data["y"][:,0],"y1":data["y"][:,1],"base0":base[:,0],"base1":base[:,1],**{f"{f}_{t}":preds[f][:,t] for f in FAMILIES for t in range(2)}})
 pq.write_table(table,out/"oof_predictions.parquet",compression="zstd",row_group_size=65536)
 meta["oof_predictions_written"]=True
 if meta["status"]=="completed":
  base_rows=np.flatnonzero(data["fit"]); base_sc=[M1.weighted_pearson(data["y"][base_rows,t],base[base_rows,t]) for t in range(2)]
  metrics={}; foldrows=[]
  for f in FAMILIES:
   pp=preds[f].astype(float); ix=np.arange(len(base)); ss=[M1.weighted_pearson(data["y"][base_rows,t],pp[base_rows,t]) for t in range(2)]
   fs=[M1.weighted_pearson(data["y"][:,t],pp[:,t]) for t in range(2)]
   metrics[f]={"suffix_wp_t0":ss[0],"suffix_wp_t1":ss[1],"suffix_wp_mean":float(np.mean(ss)),"suffix_delta_t0":ss[0]-base_sc[0],"suffix_delta_t1":ss[1]-base_sc[1],"suffix_delta_mean":float(np.mean(ss)-np.mean(base_sc)),"full_wp_t0":fs[0],"full_wp_t1":fs[1],"full_wp_mean":float(np.mean(fs))}
   for of,o in splits.items():
    rr=np.flatnonzero(np.isin(rb,o["test"])&data["fit"]); a=[M1.weighted_pearson(data["y"][rr,t],pp[rr,t]) for t in range(2)]; b=[M1.weighted_pearson(data["y"][rr,t],base[rr,t]) for t in range(2)]
    foldrows.append({"family":f,"outer_fold":of,"delta_wp_t0":a[0]-b[0],"delta_wp_t1":a[1]-b[1],"delta_wp_mean":np.mean(a)-np.mean(b),"wp_t0":a[0],"wp_t1":a[1]})
  sel_pred=np.column_stack([selected["selected_t0"],selected["selected_t1"]])
  for of,o in splits.items():
   rr=np.flatnonzero(np.isin(rb,o["test"])&data["fit"])
   for name,pp0 in (("M3_selected",sel_pred),("frozen_base",base)):
    a=[M1.weighted_pearson(data["y"][rr,t],pp0[rr,t]) for t in range(2)]
    b=[M1.weighted_pearson(data["y"][rr,t],base[rr,t]) for t in range(2)]
    foldrows.append({"family":name,"outer_fold":of,"delta_wp_t0":a[0]-b[0],"delta_wp_t1":a[1]-b[1],"delta_wp_mean":np.mean(a)-np.mean(b),"wp_t0":a[0],"wp_t1":a[1]})
  sel_suffix=[M1.weighted_pearson(data["y"][base_rows,t],sel_pred[base_rows,t]) for t in range(2)]
  sel_full=[M1.weighted_pearson(data["y"][:,t],sel_pred[:,t]) for t in range(2)]
  metrics["M3_selected"]={"suffix_wp_t0":sel_suffix[0],"suffix_wp_t1":sel_suffix[1],"suffix_wp_mean":float(np.mean(sel_suffix)),"full_wp_t0":sel_full[0],"full_wp_t1":sel_full[1],"full_wp_mean":float(np.mean(sel_full))}
  base_full=[M1.weighted_pearson(data["y"][:,t],base[:,t]) for t in range(2)]
  metrics["frozen_base"]={"suffix_wp_t0":base_sc[0],"suffix_wp_t1":base_sc[1],"suffix_wp_mean":float(np.mean(base_sc)),"full_wp_t0":base_full[0],"full_wp_t1":base_full[1],"full_wp_mean":float(np.mean(base_full))}
  (out/"metrics.json").write_text(json.dumps(metrics,indent=2)); write_csv(out/"outer_fold_metrics.csv",foldrows)
 meta["created_utc"]=datetime.now(timezone.utc).isoformat(); meta["output_sha256"]={"oof_predictions.parquet":sha(out/"oof_predictions.parquet"),"metrics.json":sha(out/"metrics.json")}
 (out/"run_manifest.json").write_text(json.dumps(meta,indent=2)); return out
def main():
 p=argparse.ArgumentParser(description=__doc__); p.add_argument("--config",type=Path,default=DEFAULT_CONFIG); print(main_run(p.parse_args().config))
if __name__=="__main__": main()
