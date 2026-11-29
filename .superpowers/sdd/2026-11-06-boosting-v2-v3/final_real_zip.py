import json, subprocess, sys, zipfile
from pathlib import Path
import numpy as np
from hft.models import load_model
from hft.submission.builder import build_submission

root=Path.cwd(); source=root/'outputs/boosting-v2-v3-integration-20261106-r2'
out=root/'outputs/boosting-v2-v3-integration-20261106-final';out.mkdir(exist_ok=False)
raw=np.load(source/'real_probe.npy')
np.save(out/'real_probe.npy',raw,allow_pickle=False)
results=[]
for version in ('v2','v3'):
 d=out/version; d.mkdir()
 model=load_model(source/version/'artifact')
 build=build_submission(source/version/'artifact',d/'submission.zip',project_root=root)
 matrix=model.create_feature_state().transform(raw)
 np.save(d/'expected.npy',model.booster.inplace_predict(matrix),allow_pickle=False)
 with zipfile.ZipFile(d/'submission.zip') as z:z.extractall(d/'runtime')
 child='''import importlib.util,json,sys,time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
p=Path(sys.argv[1]); raw=np.load(p.parent.parent/'real_probe.npy');expected=np.load(p.parent/'expected.npy')
spec=importlib.util.spec_from_file_location('solution',p/'solution.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
callback=m.PredictionModel();start=time.perf_counter();values=[]
for seq in (11,22):
 for t,row in enumerate(raw):
  value=callback.predict(SimpleNamespace(seq_ix=seq,step_in_seq=t,need_prediction=t>=99,state=row))
  if t>=99:values.append(value)
seconds=time.perf_counter()-start
actual=np.asarray(values);target=np.tile(expected[99:],(2,1));np.testing.assert_allclose(actual,target,atol=1e-5,rtol=1e-4)
if any(k in sys.modules for k in ('torch','hft','xgboost')):raise AssertionError('not isolated')
status=Path('/proc/self/status').read_text();rss=float(next(s for s in status.splitlines() if s.startswith('VmHWM:')).split()[1])/1024
print(json.dumps({'events':len(raw)*2,'seconds':seconds,'events_per_second':len(raw)*2/seconds,'peak_rss_mib':rss,'rss_source':'/proc/self/status VmHWM','max_abs_error':float(np.max(np.abs(actual-target)))}))
'''
 result=subprocess.run(['/home/andrey/.cache/connectome-boosting-submission-py311/bin/python','-I','-c',child,str(d/'runtime')],text=True,capture_output=True,check=True,timeout=180)
 record=dict(version=version,source_artifact=str(source/version/'artifact'),train_batches=1,train_rows=64,rounds=3,scope='integration smoke, not model quality evaluation',build=build,real_runtime=json.loads(result.stdout))
 results.append(record);(out/'result.json').write_text(json.dumps(results,indent=2));print(json.dumps(record),flush=True)
