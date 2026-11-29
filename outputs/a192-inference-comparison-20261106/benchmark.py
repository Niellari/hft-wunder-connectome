"""Same weights/data/CPU: archived research batching vs deployed event inference."""
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys
import time
from types import SimpleNamespace
import zipfile

import numpy as np
import onnxruntime as ort
import xgboost as xgb
from hft.data import SequenceDataset
from hft.models.boosting import A192FeatureState
from hft.utils import FEATURE_COLUMNS

ROOT = Path.cwd()
OUT = ROOT / 'outputs/a192-inference-comparison-20261106'
RUN = ROOT / 'outputs/boosting-v1-a192-2048x1024-cuda-20261105'
REF = '3265122701903e2733d9b67f3c995ac90cc499d5'
affinity = sorted(os.sched_getaffinity(0))
os.sched_setaffinity(0, {affinity[-1]})

def archived(path):
    return subprocess.check_output(['git', 'show', f'{REF}:{path}'], text=True)

ns = dict(np=np, FEATURE_COLUMNS=list(FEATURE_COLUMNS))
for path, wanted in [('src/hft/training/catboost_micro.py', {'delta', 'causal_ema'}),
                     ('experiments/f2-multioutput-core/run_core_retraining.py', {'subset_transform'})]:
    source = archived(path)
    (OUT / Path(path).name).write_text(source)
    nodes = [n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name in wanted]
    assert len(nodes) == len(wanted)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), path, 'exec'), ns)

deploy = OUT / 'deployment'
deploy.mkdir(exist_ok=True)
with zipfile.ZipFile(RUN / 'submission.zip') as z:
    z.extractall(deploy)
spec = importlib.util.spec_from_file_location('compared_solution', deploy / 'solution.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
callback = module.PredictionModel()
names = json.loads((deploy / 'deployment.json').read_text())['feature_names']
native = xgb.Booster(params={'device': 'cpu', 'nthread': 1})
native.load_model(RUN / 'artifact/weights.json')
native.set_param({'device': 'cpu', 'nthread': 1})
batches = list(SequenceDataset(ROOT / 'data/valid.parquet', mask_path=ROOT / 'data/valid_mask.parquet', max_sequences=2))
raw = [np.ascontiguousarray(b.features) for b in batches]
author = lambda x: ns['subset_transform'](x, names)
matrices = [author(x) for x in raw]
for x, matrix in zip(raw, matrices):
    np.testing.assert_array_equal(matrix, A192FeatureState(names).transform(x))
expected = np.concatenate([native.inplace_predict(m[99:]) for m in matrices])
points = [[SimpleNamespace(seq_ix=int(b.seq_ix), step_in_seq=i, need_prediction=i >= 99, state=row)
           for i, row in enumerate(x)] for b, x in zip(batches, raw)]
session = callback.session
scored = sum(len(x)-99 for x in raw)
events = sum(map(len, raw))

def features_author():
    return [author(x) for x in raw]

def features_stream():
    return [A192FeatureState(names).transform(x) for x in raw]

def trees_batch(backend):
    return np.concatenate([backend(m[99:]) for m in matrices])

def trees_stream(backend):
    return np.concatenate([np.concatenate([backend(m[i:i+1]) for i in range(99, len(m))]) for m in matrices])

def onnx(x):
    return session.run(['prediction'], {'features': x})[0]

def dmatrix(x):
    return native.predict(xgb.DMatrix(x, feature_names=names, nthread=1))

def full_batch(backend):
    return np.concatenate([backend(author(x)[99:]) for x in raw])

def full_native_stream():
    values = []
    for batch in raw:
        state = A192FeatureState(names)
        for i, row in enumerate(batch):
            f = state.update(row)
            if i >= 99:
                values.append(native.inplace_predict(f[None])[0])
    return np.asarray(values)

def full_submission():
    return np.asarray([v for batch in points for p in batch if (v := callback.predict(p)) is not None])

modes = {
    'features_author_batch': features_author,
    'features_ours_stream': features_stream,
    'trees_native_batch': lambda: trees_batch(native.inplace_predict),
    'trees_onnx_batch': lambda: trees_batch(onnx),
    'trees_native_stream_inplace': lambda: trees_stream(native.inplace_predict),
    'trees_native_stream_DMatrix': lambda: trees_stream(dmatrix),
    'trees_onnx_stream': lambda: trees_stream(onnx),
    'full_author_batch_DMatrix': lambda: full_batch(dmatrix),
    'full_batch_ONNX': lambda: full_batch(onnx),
    'full_native_stream_inplace': full_native_stream,
    'full_ours_submission': full_submission,
}
results = {k: dict(seconds=[], max_abs_error=0.0) for k in modes}
# Warm both inference backends; feature parity already warmed both generators.
native.inplace_predict(matrices[0][99:355]); onnx(matrices[0][99:355]); dmatrix(matrices[0][99:355])
for repeat in range(3):
    order = list(modes)
    random.Random(42 + repeat).shuffle(order)
    for name in order:
        start = time.perf_counter()
        value = modes[name]()
        elapsed = time.perf_counter() - start
        if name.startswith('features_'):
            for actual, wanted in zip(value, matrices):
                np.testing.assert_array_equal(actual, wanted)
        else:
            np.testing.assert_allclose(value, expected, atol=1e-5, rtol=1e-4)
            results[name]['max_abs_error'] = max(results[name]['max_abs_error'], float(np.max(np.abs(value-expected))))
        results[name]['seconds'].append(elapsed)
        print(json.dumps(dict(repeat=repeat+1, mode=name, seconds=elapsed)), flush=True)
for name, item in results.items():
    item['median_seconds'] = statistics.median(item['seconds'])
    count = scored if name.startswith('trees_') else events
    item['events_per_second'] = count / item['median_seconds']
report = dict(source_commit=REF, weights_sha256=hashlib.sha256((RUN/'artifact/weights.json').read_bytes()).hexdigest(),
              batches=[int(b.seq_ix) for b in batches], events=events, scored_rows=scored, repeats=3,
              cpu_affinity=sorted(os.sched_getaffinity(0)), native_threads=1, onnx_threads=1,
              python=sys.version, numpy=np.__version__, xgboost=xgb.__version__, onnxruntime=ort.__version__,
              feature_equality='bitwise exact on both complete batches',
              limitations='Concurrent MICRO4 training; single machine; two real batches; not full hidden test. Author has batch generator, not an archived streaming submission.',
              tree_model=native.save_config(), results=results)
(OUT / 'report.json').write_text(json.dumps(report, indent=2)+'\n')
print('COMPLETE', flush=True)
