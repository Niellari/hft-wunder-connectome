"""Build the candidate with unchanged native weights and freeze real inputs."""
from pathlib import Path
import json
import shutil
import zipfile
import numpy as np
from hft.data import SequenceDataset
from hft.submission.builder import build_submission

root = Path.cwd()
out = root / 'outputs/micro4-validation-benchmark-20261106'
run = root / 'outputs/boosting-v3-micro4-b-runtime-probe-20261106'
baseline = root / 'outputs/micro4-buffer-benchmark-20261106/candidate.zip'
shutil.copyfile(baseline, out / 'baseline.zip')
report = build_submission(run/'artifact', out/'candidate.zip', project_root=root)
(out/'build-report.json').write_text(json.dumps(report, indent=2)+'\n')
for name in ('baseline', 'candidate'):
    directory = out / name
    directory.mkdir(exist_ok=True)
    with zipfile.ZipFile(out / f'{name}.zip') as archive:
        archive.extractall(directory)
baseline_files = {p.name: p.read_bytes() for p in (out/'baseline').iterdir() if p.is_file()}
candidate_files = {p.name: p.read_bytes() for p in (out/'candidate').iterdir() if p.is_file()}
assert baseline_files.keys() == candidate_files.keys()
for name in baseline_files:
    if name != 'solution.py':
        assert baseline_files[name] == candidate_files[name], name
batches = list(SequenceDataset(root/'data/valid.parquet', mask_path=root/'data/valid_mask.parquet', max_sequences=2))
np.save(out/'inputs.npy', np.stack([b.features for b in batches]))
(out/'input-info.json').write_text(json.dumps(dict(seq_ids=[int(b.seq_ix) for b in batches], events=sum(len(b.features) for b in batches))))
print('Prepared identical model.onnx and deployment.json; only solution.py differs', flush=True)
