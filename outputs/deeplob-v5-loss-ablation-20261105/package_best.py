import os
for name in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:
    os.environ[name]='4'
import json,sys
from pathlib import Path
RUN=Path(__file__).resolve().parent
sys.path.insert(0,str(RUN/'source_snapshot'))
import torch
from hft.submission.builder import build_submission
torch.set_num_threads(4)
results=json.loads((RUN/'results.json').read_text())
assert json.loads((RUN/'status.json').read_text())['phase']=='complete'
complete={k:v for k,v in results['variants'].items() if 'full' in v}
best=max(complete,key=lambda k:complete[k]['full']['weighted_pearson'])
report=build_submission(RUN/best/'validated-artifact',RUN/'best-submission.zip',project_root=Path(results['config']['project_root']))
report.update(variant=best,local_validation_wp=complete[best]['full']['weighted_pearson'])
(RUN/'submission_report.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2),flush=True)
