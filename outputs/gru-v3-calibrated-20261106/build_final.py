import json, subprocess, zipfile
from pathlib import Path
import numpy as np
from hft.models import load_model
from hft.submission.builder import build_submission
from hft.data import SequenceDataset
root=Path('outputs/gru-v3-calibrated-20261106').resolve()
artifact=root/'artifact'
model=load_model(artifact)
output=root/'submission.zip'
report=build_submission(artifact,output,project_root=Path.cwd())
(root/'submission-report.json').write_text(json.dumps(report,indent=2))
extracted=root/'official-final-check'
with zipfile.ZipFile(output) as z:z.extractall(extracted)
(extracted/'check.py').write_bytes(Path('src/hft/submission/check_runtime.py').read_bytes())
batch=next(iter(SequenceDataset(Path('data/valid.parquet'),mask_path=Path('data/valid_mask.parquet'),max_sequences=1)))
np.save(extracted/'probe.npy',batch.features)
subprocess.run(['/home/andrey/.cache/connectome-tools/uv','run','--no-project','--','/home/andrey/.cache/connectome-boosting-submission-py311/bin/python','-I',str(extracted/'check.py'),str(extracted)],check=True)
p=model.create_predictor()
expected=np.stack([p.predict_step(x) for x in batch.features])[99:]
expected=np.concatenate([expected,expected])
actual=np.load(extracted/'actual.npy')
np.testing.assert_allclose(actual,expected,rtol=1e-4,atol=1e-5)
report=dict(python='3.11',onnxruntime='1.23.2',seq_ix=batch.seq_ix,processed_steps=80000,max_absolute_error=float(np.abs(actual-expected).max()),calibration=model.calibration,source_sha256=model.source_sha256,timing=json.loads((extracted/'timing.json').read_text()))
(root/'official-final-check-report.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report))
