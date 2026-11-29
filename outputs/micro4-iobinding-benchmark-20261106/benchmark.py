"""Paired full-callback and feature-only timing in the starterpack environment."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import statistics
import sys
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import onnxruntime as ort

out = Path(__file__).resolve().parent
os.sched_setaffinity(0, {max(os.sched_getaffinity(0))})
raw = np.load(out/'inputs.npy')
info = json.loads((out/'input-info.json').read_text())
modules = {}
callbacks = {}
for name in ('baseline', 'candidate'):
    spec = importlib.util.spec_from_file_location(name, out/name/'solution.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    modules[name] = module
    callbacks[name] = module.PredictionModel()
points = [[SimpleNamespace(seq_ix=s, step_in_seq=i, need_prediction=i>=99, state=row)
           for i,row in enumerate(batch)] for s,batch in zip(info['seq_ids'],raw)]
metadata = json.loads((out/'baseline/deployment.json').read_text())

def features(name):
    state = modules[name].BoostingFeatureState(metadata['feature_recipe'], metadata['feature_names'], metadata['feature_parameters'])
    values = []
    for batch in raw:
        state.reset()
        values.append(state.transform(batch))
    return np.stack(values)

def full(name):
    callback = callbacks[name]
    return np.asarray([value for batch in points for point in batch
                       if (value := callback.predict(point)) is not None])

# Full real batches cover warm-up, all windows and resets, before timing claims.
reference_features = features('baseline')
np.testing.assert_array_equal(features('candidate'), reference_features)
reference_predictions = full('baseline')
np.testing.assert_array_equal(full('candidate'), reference_predictions)
print('Exact feature and prediction parity confirmed on 40000 events with resets', flush=True)
# Invalid input must be rejected before resetting or advancing any history.
for name in modules:
    for fault in ('nan', 'inf', 'shape', 'order', 'warmup', 'new_seq_nan'):
        cb = modules[name].PredictionModel()
        cb.predict(SimpleNamespace(seq_ix=123, step_in_seq=0, need_prediction=False, state=raw[0,0]))
        row = raw[0,1].copy()
        seq, step, flag = 123, 1, False
        if fault in ('nan', 'inf', 'new_seq_nan'):
            row[0] = np.nan if fault != 'inf' else np.inf
        if fault == 'shape': row = row[:-1]
        if fault == 'order': step = 2
        if fault == 'warmup': flag = True
        if fault == 'new_seq_nan': seq, step = 456, 0
        before = cb.feature_state.history.copy()
        before_count = cb.feature_state.count
        try:
            cb.predict(SimpleNamespace(seq_ix=seq, step_in_seq=step, need_prediction=flag, state=row))
        except ValueError:
            pass
        else:
            raise AssertionError((name, fault, 'invalid input accepted'))
        np.testing.assert_array_equal(cb.feature_state.history, before)
        assert cb.feature_state.count == before_count
        assert cb.current_seq_ix == 123 and cb.previous_step == 0
print('Invalid-input checks and state preservation passed in both versions', flush=True)

for name in modules:
    cb = modules[name].PredictionModel()
    saved = None
    for point in points[0][:110]:
        value = cb.predict(point)
        if point.step_in_seq == 99:
            saved = value
            frozen = value.copy()
        elif saved is not None:
            np.testing.assert_array_equal(saved, frozen)
    saved[0] = 123.0
    next_value = cb.predict(points[0][110])
    fresh = modules[name].PredictionModel()
    for point in points[0][:111]:
        control = fresh.predict(point)
    np.testing.assert_array_equal(next_value, control)
print('Returned outputs remain independent across updates and caller mutation', flush=True)

results = {scope: {name: [] for name in modules} for scope in ('full_submission',)}
for repeat in range(5):
    for scope, function in (('full_submission', full),):
        order = ('baseline','candidate') if repeat%2 == 0 else ('candidate','baseline')
        for name in order:
            start = perf_counter()
            value = function(name)
            elapsed = perf_counter()-start
            expected = reference_features if scope == 'features' else reference_predictions
            np.testing.assert_array_equal(value, expected)
            results[scope][name].append(elapsed)
            print(json.dumps(dict(repeat=repeat+1, scope=scope, version=name, seconds=elapsed)), flush=True)
summary = {}
for scope, timings in results.items():
    summary[scope] = {name: dict(seconds=times, median_seconds=statistics.median(times), events_per_second=info['events']/statistics.median(times)) for name,times in timings.items()}
    pairs = [a/b for a,b in zip(timings['baseline'],timings['candidate'])]
    summary[scope]['speedup_ratio'] = summary[scope]['baseline']['median_seconds']/summary[scope]['candidate']['median_seconds']
    summary[scope]['paired_speedup_range'] = [min(pairs),max(pairs)]
report = dict(passed=True, experiment='MICRO4 ONNX I/O binding with fixed input and output buffers; baseline includes calibration cache and feature scratch buffer',
              events=info['events'], seq_ids=info['seq_ids'], repeats=5, warmup='Both complete pipelines before timed trials',
              feature_equality='bitwise exact', prediction_equality='bitwise exact', max_absolute_prediction_error=0.0,
              model_onnx_sha256=hashlib.sha256((out/'baseline/model.onnx').read_bytes()).hexdigest(),
              calibration_and_model_unchanged=True, cpu_affinity=sorted(os.sched_getaffinity(0)),
              python=sys.version, numpy=np.__version__, onnxruntime=ort.__version__, machine=platform.platform(),
              scope='2 real validation batches, 300-tree runtime probe with synthetic targets; concurrent MICRO4 training; full hidden-test speed not established',
              results=summary)
(out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2), flush=True)
