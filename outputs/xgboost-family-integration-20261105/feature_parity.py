"""Run frozen research F2 code without its optional training imports."""
import ast
import hashlib
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf
from hft.data import SequenceDataset
from hft.models.boosting import A192FeatureState
from hft.utils import FEATURE_COLUMNS

root = Path.cwd()
out = root / 'outputs/xgboost-family-integration-20261105'
commit = '3265122701903e2733d9b67f3c995ac90cc499d5'
source = subprocess.check_output(['git', 'show', f'{commit}:src/hft/training/catboost_micro.py'], text=True)
tree = ast.parse(source)
# Execute only original feature functions/classes and group assignments.
function_names = {'feature_groups', 'delta', 'causal_ema', 'group_stats', 'feature_schema', 'transform'}
assignment_names = {'GROUPS', 'PRICE', 'VOLUME_TRADE', 'PRICE_GROUPS', 'VOLUME_GROUPS', 'LAGS', 'EMA_SPANS'}
body = []
for node in tree.body:
    if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in function_names | {'FeatureParameters'}:
        body.append(node)
    elif isinstance(node, ast.Assign):
        target = ast.unparse(node.targets[0]).split('[')[0]
        if target in assignment_names:
            body.append(node)
namespace = dict(np=np, dataclass=dataclass, FEATURE_COLUMNS=FEATURE_COLUMNS)
exec(compile(ast.Module(body=body, type_ignores=[]), '<frozen-research-features>', 'exec'), namespace)
names = list(OmegaConf.load(root / 'src/hft/configs/models/boosting/v1.yaml').feature_names)
batch = next(iter(SequenceDataset(root / 'data/valid.parquet', mask_path=root / 'data/valid_mask.parquet', max_sequences=1)))
full = namespace['transform'](batch.features, 'F2', None)
columns = namespace['feature_schema']('F2')
expected = full[:, [columns.index(name) for name in names]]
actual = A192FeatureState(names).transform(batch.features)
np.testing.assert_array_equal(actual, expected)
result = dict(passed=True, source_commit=commit, original_source_sha256=hashlib.sha256(source.encode()).hexdigest(),
              seq_ix=int(batch.seq_ix), rows=len(actual), features=len(names), exact_equal=True,
              max_absolute_error=float(np.max(np.abs(actual-expected))), values_sha256=hashlib.sha256(actual.tobytes()).hexdigest())
(out / 'feature-parity.json').write_text(json.dumps(result, indent=2)+'\n')
print(json.dumps(result, indent=2))
