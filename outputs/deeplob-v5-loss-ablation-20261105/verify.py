import sys,json,zipfile,hashlib
from pathlib import Path
import torch,yaml
run=Path(__file__).resolve().parent
sys.path.insert(0,str(run))
from losses import selftest
selftest()
r=json.loads((run/'results.json').read_text())
assert len(r['variants'])==4
assert len({v['initial_weights_sha256'] for v in r['variants'].values()})==1
for name,v in r['variants'].items():
    assert v['initial_optimizer_steps']==[26228]
    assert v['final_optimizer_steps']==[28756]
    assert v['training_statistics']['updates']==2528
    assert v['selection']['blocks']==256
for name in ['mse','weighted_mse']:
    v=r['variants'][name]
    assert v['full']['blocks']==1873 and v['full']['selected_rows']==3528273
    assert v['heldout']['blocks']==1617
    assert v['heldout']['selected_rows']+v['selection']['selected_rows']==3528273
    original=torch.load(run/name/'artifact/weights.pt',map_location='cpu',weights_only=True)['current']
    saved=torch.load(run/name/'validated-artifact/weights.pt',map_location='cpu',weights_only=True)['current']
    assert original.keys()==saved.keys()
    assert all(torch.equal(original[k],saved[k]) for k in original)
    metadata=yaml.safe_load((run/name/'validated-artifact/metadata.yaml').read_text())
    assert metadata['full_validation']==v['full']
manifest=json.loads((run/'manifest.json').read_text())
for part in ['train','validation']:
    saved=manifest[part];st=Path(saved['path']).stat()
    assert st.st_size==saved['size'] and st.st_mtime_ns==saved['mtime_ns']
package=json.loads((run/'submission_report.json').read_text())
assert package['isolated_check'] is True and package['variant']=='weighted_mse'
assert package['max_absolute_error']<1e-5
with zipfile.ZipFile(run/'best-submission.zip') as z:
    assert z.testzip() is None
    assert set(z.namelist())=={'solution.py','model.onnx','deployment.json'}
checks=dict(passed=True,variants=4,updates_per_variant=2528,full_validation_sequences=1873,full_validation_scored_rows=3528273,saved_weights_match_validated=True,source_data_unchanged=True,submission_crc_ok=True,submission_sha256=hashlib.sha256((run/'best-submission.zip').read_bytes()).hexdigest())
(run/'verification.json').write_text(json.dumps(checks,indent=2)+'\n')
print(json.dumps(checks,indent=2))
