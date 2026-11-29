"""Frozen stepper vs batch features: exact real-data state, predictions and timing."""
import ast
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
from time import perf_counter, process_time
import numpy as np
import psutil
import xgboost
from hft.data import SequenceDataset
from hft.models import load_model
from hft.models.boosting import BoostingFeatureState
from hft.utils import GlobalAccumulator

root = Path.cwd()
out = Path(__file__).resolve().parent
os.sched_setaffinity(0, {max(os.sched_getaffinity(0))})
tree = ast.parse((out/'boosting_before.py').read_text())
node = next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='BoostingFeatureState')
namespace = dict(np=np,json=json,hashlib=hashlib)
exec(compile(ast.Module(body=[node],type_ignores=[]),'frozen_stepper','exec'),namespace)
Old = namespace['BoostingFeatureState']
artifact = root/'outputs/boosting-v3-micro4-b-runtime-probe-20261106/artifact'
model = load_model(artifact)
model.booster.set_param({'device':'cpu','nthread':1})
batches = list(SequenceDataset(root/'data/valid.parquet',mask_path=root/'data/valid_mask.parquet',max_sequences=2))
events = sum(len(b.features) for b in batches)

def state(cls):
    return cls('micro4-b-v1', model.feature_names, model.feature_parameters)

def assert_state(left,right):
    for key in ('history','count','event_age','event_run','event_count','event_signed','event_ema','_micro4_buffer'):
        np.testing.assert_array_equal(getattr(left,key),getattr(right,key))
    for h in (4,16,64):
        np.testing.assert_array_equal(left.averages[h],right.averages[h])

def run(cls,predict):
    s=state(cls)
    acc=GlobalAccumulator()
    for b in batches:
        s.reset()
        features=s.transform(b.features)
        if predict:
            predictions=model.booster.inplace_predict(features,iteration_range=(0,model.best_round))
            acc.add(b.targets,predictions,b.need_prediction & b.is_scored)
    return acc.result() if predict else None

# Full, split, warm state and one subsequent step on actual data.
accumulators=[GlobalAccumulator(),GlobalAccumulator()]
for b in batches:
    old,new=state(Old),state(BoostingFeatureState)
    expected=old.transform(b.features)
    actual=new.transform(b.features)
    np.testing.assert_array_equal(actual,expected)
    assert_state(new,old)
    np.testing.assert_array_equal(new.update(b.features[0]),old.update(b.features[0]))
    split=state(BoostingFeatureState)
    pieces=[split.transform(b.features[:37]),split.transform(b.features[37:513]),split.transform(b.features[513:])]
    np.testing.assert_array_equal(np.concatenate(pieces),expected)
    for a,features in zip(accumulators,(expected,actual)):
        pred=model.booster.inplace_predict(features,iteration_range=(0,model.best_round))
        a.add(b.targets,pred,b.need_prediction & b.is_scored)
    pred0=model.booster.inplace_predict(expected)
    pred1=model.booster.inplace_predict(actual)
    np.testing.assert_array_equal(pred0,pred1)
assert accumulators[0].result()==accumulators[1].result()
print('Exact real-batch features, state, subsequent step, predictions and Global WP',flush=True)
timings={scope:{name:[] for name in ('stepper','batch')} for scope in ('features','features_and_trees')}
cpu={scope:{name:[] for name in ('stepper','batch')} for scope in timings}
for repeat in range(3):
    for scope in timings:
        order=('stepper','batch') if repeat%2==0 else ('batch','stepper')
        for name in order:
            start,clock=perf_counter(),process_time()
            run(Old if name=='stepper' else BoostingFeatureState,scope=='features_and_trees')
            elapsed=perf_counter()-start
            cpu[scope][name].append(process_time()-clock)
            timings[scope][name].append(elapsed)
            print(json.dumps(dict(repeat=repeat+1,scope=scope,variant=name,seconds=elapsed)),flush=True)
summary={}
for scope in timings:
    summary[scope]={name:dict(seconds=t,median_seconds=statistics.median(t),events_per_second=events/statistics.median(t),cpu_seconds=cpu[scope][name]) for name,t in timings[scope].items()}
    summary[scope]['speedup']=summary[scope]['stepper']['median_seconds']/summary[scope]['batch']['median_seconds']
with open('/proc/self/status') as f:
    peak=next(line.strip() for line in f if line.startswith('VmHWM:'))
report=dict(passed=True,events=events,batches=[int(b.seq_ix) for b in batches],repeats=3,
            feature_state_and_prediction_equality='bitwise exact',global_wp=accumulators[0].result(),
            peak_process_rss=peak,process_rss_mib=psutil.Process().memory_info().rss/2**20,
            python=sys.version,numpy=np.__version__,xgboost=xgboost.__version__,threads=1,
            baseline='Frozen code with parameter cache and feature buffer; excludes submission-only I/O binding',
            artifact=str(artifact),weights_sha256=hashlib.sha256((artifact/'weights.json').read_bytes()).hexdigest(),
            scope='Two full real validation batches; runtime probe weights with synthetic training targets; concurrent validation; WP is only parity proof, not model quality',results=summary)
(out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2),flush=True)
