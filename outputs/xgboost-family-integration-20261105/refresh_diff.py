import difflib
import hashlib
import json
from pathlib import Path

root = Path.cwd()
out = root/'outputs/xgboost-family-integration-20261105'
changed = [
 'CHANGELOG.md','README.md','docs/model_workflows.md','model_registry/README.md','model_registry/dashboard_template.html',
 'pyproject.toml','uv.lock','src/hft/models/__init__.py','src/hft/models/artifacts.py','src/hft/models/base.py',
 'src/hft/scripts/workflows.py','src/hft/submission/builder.py','src/hft/submission/check_runtime.py',
 'src/hft/submission/export.py','src/hft/submission/runtime.py','src/hft/models/boosting.py','tests/test_boosting.py',
 'src/hft/configs/models/boosting/base.yaml','src/hft/configs/models/boosting/v1.yaml','src/hft/configs/training/boosting.yaml',
 'docs/superpowers/specs/2026-11-05-xgboost-family-design.md','docs/superpowers/plans/2026-11-05-xgboost-family.md',
]
patch = []
for name in changed:
    before = out/'before'/name.replace('/', '__')
    old = before.read_text().splitlines(keepends=True) if before.exists() else []
    new = (root/name).read_text().splitlines(keepends=True)
    patch.extend(difflib.unified_diff(old,new,fromfile=f'initial/{name}' if before.exists() else '/dev/null',tofile=f'current/{name}'))
(out/'task.diff').write_text(''.join(patch))
protected = ['src/hft/models/deeplob.py','src/hft/models/training.py','src/hft/configs/models/deeplob/base.yaml','tests/test_training.py']
manifest = {name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in changed}
integrity = {name:(root/name).read_bytes()==(out/'before'/name.replace('/', '__')).read_bytes() for name in protected}
assert all(integrity.values()), integrity
(out/'task-source-manifest.json').write_text(json.dumps(dict(sha256=manifest,preexisting_unrelated_content_preserved=integrity),indent=2)+'\n')
print(f'{len(patch)} task-specific diff lines; protected files unchanged: {len(integrity)}')
