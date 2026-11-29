"""Intended-size native/standalone parity and single-event CPU performance."""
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
from hft.data import SequenceDataset
from hft.models import load_model

ROOT = Path.cwd()
RUN = ROOT/'outputs/boosting-v1-a192-512x1024-cuda-20261105'
PROBE = RUN/'starterpack-probe'
PROBE.mkdir()
with zipfile.ZipFile(RUN/'submission.zip') as archive:
    archive.extractall(PROBE)
shutil.copyfile(ROOT/'src/hft/submission/check_runtime.py', PROBE/'check.py')
batch = next(iter(SequenceDataset(ROOT/'data/valid.parquet', mask_path=ROOT/'data/valid_mask.parquet', max_sequences=1)))
np.save(PROBE/'probe.npy', batch.features, allow_pickle=False)
python = '/home/andrey/.cache/connectome-boosting-submission-py311/bin/python'
versions = subprocess.check_output([python,'-I','-c','import sys,numpy,onnxruntime,pyarrow; print(sys.version); print(numpy.__version__,onnxruntime.__version__,pyarrow.__version__)'],text=True)
with (RUN/'starterpack-probe.log').open('w') as log:
    proc = subprocess.Popen([python,'-I',str(PROBE/'check.py'),str(PROBE)], cwd=PROBE,
                            env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1'),stdout=log,stderr=log)
    peak = 0
    while proc.poll() is None:
        try:
            peak = max(peak, psutil.Process(proc.pid).memory_info().rss)
        except psutil.NoSuchProcess:
            pass
        time.sleep(.02)
    if proc.returncode:
        raise RuntimeError((RUN/'starterpack-probe.log').read_text())
model = load_model(RUN/'artifact')
predictor = model.create_predictor()
expected = np.stack([predictor.predict_step(row) for row in batch.features])[99:]
expected = np.concatenate([expected,expected])
actual = np.load(PROBE/'actual.npy',allow_pickle=False)
np.testing.assert_allclose(actual,expected,atol=1e-5,rtol=1e-4)
timing = json.loads((PROBE/'timing.json').read_text())
result = dict(passed=True, rounds=model.trained_rounds, best_round=model.best_round,
              real_batch_seq_ix=int(batch.seq_ix), events=timing['processed_steps'],
              max_absolute_error=float(np.max(np.abs(actual-expected))),
              events_per_second=timing['processed_steps']/timing['elapsed_seconds'],
              elapsed_seconds=timing['elapsed_seconds'],peak_rss_mib=peak/2**20,
              zip_size_bytes=(RUN/'submission.zip').stat().st_size,
              versions=versions, native_weights_sha256=hashlib.sha256((RUN/'artifact/weights.json').read_bytes()).hexdigest(),
              scope='one full real validation batch replayed with resets, 80k events; local CPU benchmark; full hidden-test runtime unverified')
(RUN/'runtime-proof.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
