"""Balanced three-way end-to-end comparison on the same model and real events."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import statistics
from time import perf_counter
from types import SimpleNamespace
import numpy as np
import onnxruntime as ort

root = Path.cwd()
out = Path(__file__).resolve().parent
os.sched_setaffinity(0, {max(os.sched_getaffinity(0))})
directories = {
    'original': root/'outputs/micro4-cache-benchmark-20261106/baseline',
    'first_two': root/'outputs/micro4-buffer-benchmark-20261106/candidate',
    'with_iobinding': out/'candidate',
}
raw = np.load(out/'inputs.npy')
ids = json.loads((out/'input-info.json').read_text())['seq_ids']
points = [[SimpleNamespace(seq_ix=s, step_in_seq=i, need_prediction=i>=99, state=row)
           for i,row in enumerate(batch)] for s,batch in zip(ids,raw)]
callbacks = {}
for name, directory in directories.items():
    for filename in ('model.onnx','deployment.json'):
        assert (directory/filename).read_bytes()==(directories['original']/filename).read_bytes()
    spec = importlib.util.spec_from_file_location(name, directory/'solution.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    cb = callbacks[name] = module.PredictionModel()
    for i,row in enumerate(raw[0,:2000]):
        cb.predict(SimpleNamespace(seq_ix=-1, step_in_seq=i, need_prediction=i>=99, state=row))

times = {name:[] for name in directories}
expected = None
names = list(directories)
for repeat in range(3):
    for name in names[repeat:]+names[:repeat]:
        cb = callbacks[name]
        start = perf_counter()
        values = np.asarray([v for batch in points for p in batch if (v:=cb.predict(p)) is not None])
        elapsed = perf_counter()-start
        if expected is None:
            expected = values.copy()
        np.testing.assert_array_equal(values,expected)
        times[name].append(elapsed)
        print(json.dumps(dict(repeat=repeat+1, variant=name, seconds=elapsed)),flush=True)
summary = {name:dict(seconds=t, median_seconds=statistics.median(t), events_per_second=40000/statistics.median(t)) for name,t in times.items()}
report = dict(events=40000, repeats=3, prediction_equality='bitwise exact', results=summary,
              total_speedup=summary['original']['median_seconds']/summary['with_iobinding']['median_seconds'],
              weights_and_calibration='identical in all three ZIPs',
              model_sha256=hashlib.sha256((directories['original']/'model.onnx').read_bytes()).hexdigest(),
              onnxruntime=ort.__version__, numpy=np.__version__, threads=1,
              order='rotated to balance all three positions',
              scope='Local runtime probe, 300 trees with synthetic targets, concurrent training; hidden-test timing not verified')
(out/'final-comparison.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2),flush=True)
