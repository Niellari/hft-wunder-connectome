"""Small synthetic-trained model; real-event proof in starterpack Python3.11."""
import hashlib
import json
import os
import shutil
import subprocess
import time
import zipfile
from pathlib import Path

import numpy as np
import psutil
from omegaconf import OmegaConf

from hft.data import SequenceBatch,SequenceDataset
from hft.models.boosting import XGBoostModel,BoostingTrainingConfig
from hft.submission.builder import build_submission
from hft.utils import FEATURE_COLUMNS

RUN=Path(__file__).resolve().parent
cfg=OmegaConf.load(RUN/'proof-config.yaml')
root=Path(cfg.project_root)
params=OmegaConf.to_container(OmegaConf.load(root/'src/hft/configs/models/boosting/v1.yaml'))
rng=np.random.default_rng(cfg.seed)
x=rng.normal(0,.3,(20000,112)).astype(np.float32)
y=np.column_stack([x[:,0]+x[:,4],x[:,22]-x[:,3]]).astype(np.float32)
steps=np.arange(20000)
batch=SequenceBatch(11,steps,x,y,steps>=99,None,tuple(FEATURE_COLUMNS))
model=XGBoostModel(params['feature_names'],max_depth=2,min_child_weight=1,gamma=0.,subsample=1.,colsample_bytree=1.)
model.fit((batch,),training=BoostingTrainingConfig(device='cpu',rounds=5,rows_per_batch=256))
source=RUN/'small-artifact'
model.save(source)
report=build_submission(source,RUN/'small-submission.zip',project_root=root)
probe=RUN/'starterpack-probe'
probe.mkdir()
with zipfile.ZipFile(RUN/'small-submission.zip') as archive:archive.extractall(probe)
shutil.copyfile(root/'src/hft/submission/check_runtime.py',probe/'check.py')
valid=next(iter(SequenceDataset(root/cfg.valid,mask_path=root/cfg.mask,max_sequences=1)))
np.save(probe/'probe.npy',valid.features,allow_pickle=False)
versions=subprocess.check_output([cfg.submission_python,'-I','-c',
    'import sys,numpy,onnxruntime,pyarrow; print(sys.version); print(numpy.__version__,onnxruntime.__version__,pyarrow.__version__)'],text=True)
env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
with (RUN/'starterpack-probe.log').open('w') as log:
    child=subprocess.Popen([cfg.submission_python,'-I',str(probe/'check.py'),str(probe)],cwd=probe,env=env,stdout=log,stderr=log)
    peak=0
    while child.poll() is None:
        try:peak=max(peak,psutil.Process(child.pid).memory_info().rss)
        except psutil.NoSuchProcess:pass
        time.sleep(.02)
    assert child.returncode==0,(RUN/'starterpack-probe.log').read_text()
actual=np.load(probe/'actual.npy')
predictor=model.create_predictor()
expected=np.stack([predictor.predict_step(row) for row in valid.features])[99:]
expected=np.concatenate([expected,expected])
np.testing.assert_allclose(actual,expected,rtol=1e-4,atol=1e-5)
timing=json.loads((probe/'timing.json').read_text())
result=dict(passed=True,scope='small synthetic-trained model, complete real validation batch repeated with reset; not a quality/training benchmark',
    versions=versions,rows=len(valid.steps),events=timing['processed_steps'],
    max_absolute_error=float(np.max(np.abs(actual-expected))),elapsed_seconds=timing['elapsed_seconds'],
    events_per_second=timing['processed_steps']/timing['elapsed_seconds'],peak_rss_mib=peak/2**20,
    build_report=report,weight_sha256=hashlib.sha256((source/'weights.json').read_bytes()).hexdigest())
(RUN/'runtime-proof.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
