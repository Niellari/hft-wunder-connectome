"""Small real-data integration run; no full training or leaderboard claim."""
import json, resource, subprocess, sys, time, zipfile
from pathlib import Path

import numpy as np
from hydra.utils import instantiate
from omegaconf import OmegaConf
from hft.data import SequenceDataset
from hft.models.boosting import BoostingTrainingConfig
from hft.submission.builder import build_submission

root=Path.cwd()
out=root/'outputs/boosting-v2-v3-integration-20261106-r2'
out.mkdir(exist_ok=False)
raw=next(iter(SequenceDataset(root/'data/train.parquet', max_sequences=1))).features
np.save(out/'real_probe.npy',raw,allow_pickle=False)
results=[]
for version in ('v2','v3'):
 d=out/version; d.mkdir()
 base=OmegaConf.to_container(OmegaConf.load(root/'src/hft/configs/models/boosting/base.yaml'),resolve=True)
 cfg=OmegaConf.to_container(OmegaConf.load(root/f'src/hft/configs/models/boosting/{version}.yaml'),resolve=True)
 base.pop('defaults'); cfg.pop('defaults'); base.update(cfg)
 model=instantiate(base)
 started=time.perf_counter()
 model.fit(SequenceDataset(root/'data/train.parquet',max_sequences=1),training=BoostingTrainingConfig(device='cuda',rounds=3,max_train_batches=1,rows_per_batch=64))
 fit_seconds=time.perf_counter()-started
 model.save(d/'artifact')
 report=build_submission(d/'artifact',d/'submission.zip',project_root=root)
 matrix=model.create_feature_state().transform(raw)
 # Independent archived formulas also checked on a complete real batch.
 sys.path.insert(0,str(root/'tests'))
 import boosting_reference as ref
 if version=='v2':
  frozen=list(OmegaConf.load(root/'src/hft/configs/models/boosting/v1.yaml').feature_names)
  reference=ref.b252(raw,frozen,model.feature_parameters)
 else:
  p=model.feature_parameters
  state=ref.State([np.asarray(v,np.float32) for v in p['means']],[np.asarray(v,np.float32) for v in p['components']],np.asarray(p['event_scale'],np.float32))
  reference=np.column_stack((ref.f2(raw),ref.pca_features(raw,state),ref.event_features(raw,state)))
 np.testing.assert_allclose(matrix,reference,atol=1e-6,rtol=1e-5)

 expected=model.booster.copy(); expected.set_param({'device':'cpu','nthread':1})
 np.save(d/'expected.npy',expected.inplace_predict(matrix),allow_pickle=False)
 with zipfile.ZipFile(d/'submission.zip') as archive: archive.extractall(d/'runtime')
 child='''import importlib.util,json,resource,time,sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
p=Path(sys.argv[1]); raw=np.load(p.parent.parent/'real_probe.npy'); expected=np.load(p.parent/'expected.npy')
spec=importlib.util.spec_from_file_location('solution',p/'solution.py'); module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
model=module.PredictionModel(); started=time.perf_counter(); predictions=[]
for seq in (11,22):
 for step,row in enumerate(raw):
  value=model.predict(SimpleNamespace(seq_ix=seq,step_in_seq=step,need_prediction=step>=99,state=row))
  if step>=99: predictions.append(value)
actual=np.asarray(predictions); target=np.tile(expected[99:],(2,1)); np.testing.assert_allclose(actual,target,atol=1e-5,rtol=1e-4)
seconds=time.perf_counter()-started
print(json.dumps({'events':len(raw)*2,'seconds':seconds,'events_per_second':len(raw)*2/seconds,'peak_rss_mib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,'max_abs_error':float(np.max(np.abs(actual-target)))}))
'''
 completed=subprocess.run(['/home/andrey/.cache/connectome-boosting-submission-py311/bin/python','-I','-c',child,str(d/'runtime')],text=True,capture_output=True,check=True,timeout=150)
 row=dict(version=version,recipe=model.feature_recipe,train_batches=1,train_rows=64,rounds=3,fit_seconds=fit_seconds,actual_device=model.training_state['actual_device'],zip_size=report['size_bytes'],synthetic_zip_check=report,real_runtime=json.loads(completed.stdout))
 results.append(row)
 (out/'result.json').write_text(json.dumps(results,indent=2))
 print(json.dumps(row),flush=True)
