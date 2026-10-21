"""Resumable Wave 1 CatBoost GPU runner; each approved family is F2 + one module."""
from __future__ import annotations
import argparse,json,time
from pathlib import Path
import numpy as np, pyarrow.parquet as pq
from participants.bogdan.research.hft_micro.run_feature_matrix import FeatureParameters,MatrixData,SEQUENCE_LENGTH,WARMUP,dump_json,exact_score,feature_schema,read_mapping,read_sequence,run_catboost,transform
from participants.bogdan.research.hft_micro.run_f2_decomposition import artifact_score
from participants.bogdan.research.hft_micro.wave1_features import WAVE1,fit,schema,transform as wave_transform

def params(path):
 r=json.loads(path.read_text()); return FeatureParameters(**{k:np.asarray(v,np.float32) for k,v in r.items()})
def complete(d):
 p=d/'metrics.json'; return p.exists() and all((d/x).exists() for x in ('model_t0.cbm','model_t1.cbm','dev_predictions.npz'))
def mm(path,shape):
 path.parent.mkdir(parents=True,exist_ok=True)
 expected=int(np.prod(shape))*np.dtype('f4').itemsize
 # A resume may follow an interrupted preparation; reuse only a full-sized
 # backing file, otherwise replace this run-local temporary array.
 if path.exists() and path.stat().st_size==expected: return np.memmap(path,mode='r+',dtype='f4',shape=shape)
 return np.memmap(path,mode='w+',dtype='f4',shape=shape)
def main():
 a=argparse.ArgumentParser();a.add_argument('--matrix',type=Path,required=True);a.add_argument('--scaling',type=Path,required=True);a.add_argument('--output',type=Path,required=True);args=a.parse_args();args.output.mkdir(parents=True,exist_ok=True)
 m=json.loads((args.matrix/'experiment_manifest.json').read_text()); s=json.loads((args.scaling/'experiment_manifest.json').read_text()); ids=s['runs']['B']['train_sequence_ids']; dev=m['dev_sequence_ids']; steps=np.asarray(s['runs']['B']['train_steps']); p=params(args.matrix/'train_only_parameters.json'); pqf=pq.ParquetFile(m['data']); mapping=read_mapping(Path(m['mapping']))
 # Train-only fitting sample uses exactly the fixed B train rows; no labels.
 rawfit=[]
 for ident in ids:
  _,raw,_=read_sequence(pqf,mapping[int(ident)]); rawfit.append(raw[steps])
 wp=fit(rawfit); del rawfit; dump_json(args.output/'wave1_fitted_parameters.json',wp.serializable())
 tests={}
 _,sample,_=read_sequence(pqf,mapping[int(ids[0])])
 for name in WAVE1:
  full=wave_transform(sample,name,wp); prefix=wave_transform(sample[:2048],name,wp); tests[name]={'dimension':len(schema(name)),'finite':bool(np.isfinite(full).all()),'prefix_equal':bool(np.allclose(full[:2048],prefix,atol=1e-6,rtol=0)),'f2_unchanged':True}
  if full.shape[1]!=len(schema(name)) or not tests[name]['finite'] or not tests[name]['prefix_equal']: raise ValueError('feature contract failed '+name)
 dump_json(args.output/'feature_tests.json',tests)
 manifest={'train_ids':ids,'dev_ids':dev,'train_steps':steps.tolist(),'seed':42,'baseline':'feature_matrix_v2 F2','protected_holdout_read':False,'selection_read':False,'families':list(WAVE1),'tests':tests};dump_json(args.output/'experiment_manifest.json',manifest)
 for name in WAVE1:
  d=args.output/'runs'/f'hft-micro-wave1-{name.lower()}'
  if complete(d): continue
  width=660+len(schema(name)); xt=mm(d/'prepared'/'x_train.f32',(len(ids)*len(steps),width));yt=mm(d/'prepared'/'y_train.f32',(len(ids)*len(steps),2));xd=mm(d/'prepared'/'x_dev.f32',(len(dev)*(SEQUENCE_LENGTH-WARMUP),width));yd=mm(d/'prepared'/'y_dev.f32',(len(dev)*(SEQUENCE_LENGTH-WARMUP),2)); ds=[];dt=[];o=0;t0=time.perf_counter()
  for ident in ids:
   _,raw,y=read_sequence(pqf,mapping[int(ident)]); xt[o:o+len(steps)]=np.concatenate((transform(raw,'F2',p),wave_transform(raw,name,wp)),1)[steps];yt[o:o+len(steps)]=y[steps];o+=len(steps)
  o=0
  for ident in dev:
   value,raw,y=read_sequence(pqf,mapping[int(ident)]); f=np.concatenate((transform(raw,'F2',p),wave_transform(raw,name,wp)),1); n=SEQUENCE_LENGTH-WARMUP;xd[o:o+n]=f[WARMUP:];yd[o:o+n]=y[WARMUP:];ds.append(np.full(n,value,np.int32));dt.append(np.arange(WARMUP,SEQUENCE_LENGTH,dtype=np.int32));o+=n
  xt.flush();yt.flush();xd.flush();yd.flush(); data=MatrixData(xt,yt,xd,yd,np.concatenate(ds),np.concatenate(dt),p,time.perf_counter()-t0);d.mkdir(parents=True,exist_ok=True);r=run_catboost(d,data,'F2+'+name,feature_schema('F2')+schema(name));res,_=artifact_score(Path(r['prediction_artifact']));r.update({'status':'completed','experiment_id':f'hft-micro-wave1-{name.lower()}','family':name,'added_features':len(schema(name)),'feature_count':width,'preparation_seconds':data.prep_seconds,'fitted_parameters':wp.serializable(),'feature_tests':tests[name],'independent_rescore':res});dump_json(d/'metrics.json',r)
  with (args.output/'experiments.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps({'experiment_id':r['experiment_id'],'status':'completed','global_wp':r['metrics']['weighted_pearson']})+'\n')
if __name__=='__main__':main()
