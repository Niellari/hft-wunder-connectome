import json, subprocess, zipfile
from pathlib import Path
import numpy as np
from hft.models.gru import PretrainedGRUModel
from hft.submission.builder import build_submission
from hft.data import SequenceDataset
root=Path('outputs/gru-v3-calibrated-20261106/compatibility').resolve()
root.mkdir(parents=True,exist_ok=True)
model=PretrainedGRUModel('wnn_connectome_starterpack/baseline/baseline.onnx',calibration=dict(a=[.7,1.3],b=[-.12,.04]))
artifact=root/'artifact'
if not artifact.exists():model.save(artifact)
output=root/'submission.zip'
if not output.exists():build_submission(artifact,output,project_root=Path.cwd())
with zipfile.ZipFile(output) as z:z.extractall(root/'extracted')
check=Path('src/hft/submission/check_runtime.py')
(root/'extracted/check.py').write_bytes(check.read_bytes())
batch=next(iter(SequenceDataset(Path('data/valid.parquet'),mask_path=Path('data/valid_mask.parquet'),max_sequences=1)))
np.save(root/'extracted/probe.npy',batch.features)
subprocess.run(['/home/andrey/.cache/connectome-tools/uv','run','--no-project','--','/home/andrey/.cache/connectome-boosting-submission-py311/bin/python','-I',str(root/'extracted/check.py'),str(root/'extracted')],check=True)
p=model.create_predictor()
expected=np.stack([p.predict_step(x) for x in batch.features])[99:]
expected=np.concatenate([expected,expected])
actual=np.load(root/'extracted/actual.npy')
np.testing.assert_allclose(actual,expected,rtol=1e-4,atol=1e-5)
report=dict(python='3.11',onnxruntime='1.23.2',seq_ix=batch.seq_ix,steps=80000,returned_predictions=len(actual),max_absolute_error=float(np.abs(actual-expected).max()),timing=json.loads((root/'extracted/timing.json').read_text()))
(root/'report.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report))
