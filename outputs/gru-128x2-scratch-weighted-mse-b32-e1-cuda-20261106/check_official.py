import json
import subprocess
import zipfile
from pathlib import Path

import numpy as np
import torch
from hft.data import SequenceDataset
from hft.models import load_model

out = Path(__file__).resolve().parent
root = Path.cwd()
extracted = out / 'official-check'
with zipfile.ZipFile(out / 'submission.zip') as archive:
    assert archive.testzip() is None
    archive.extractall(extracted)
(extracted / 'check.py').write_bytes((root / 'src/hft/submission/check_runtime.py').read_bytes())
batch = next(iter(SequenceDataset(root / 'data/valid.parquet', mask_path=root / 'data/valid_mask.parquet', max_sequences=1)))
np.save(extracted / 'probe.npy', batch.features)
subprocess.run(['/home/andrey/.cache/connectome-tools/uv', 'run', '--no-project', '--', '/home/andrey/.cache/connectome-boosting-submission-py311/bin/python', '-I', str(extracted / 'check.py'), str(extracted)], check=True)
torch.set_num_threads(4)
torch.set_num_interop_threads(1)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
model = load_model(out / 'best-mini-artifact')
model.network.to('cuda')
expected = next(model.predict([batch])).predictions[99:]
expected = np.concatenate([expected, expected])
actual = np.load(extracted / 'actual.npy')
np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)
report = dict(python='3.11', onnxruntime='1.23.2', processed_steps=80000,
              max_absolute_error=float(np.abs(actual-expected).max()),
              timing=json.loads((extracted / 'timing.json').read_text()),
              comparison='Exported CPU ORT vs native CUDA float32 predictions, real20k batch repeated with resets')
(out / 'official-check-report.json').write_text(json.dumps(report, indent=2))
print(json.dumps(report))
