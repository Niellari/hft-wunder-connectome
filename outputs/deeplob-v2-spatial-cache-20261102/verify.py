"""Exercise exact cache hits, every recurrent state, and ONNX branch execution."""

from collections import Counter
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import onnxruntime as ort

from hft.utils import DataPoint

ROOT=Path(__file__).resolve().parent


class CountSession:
    def __init__(self, session):
        self.session=session
        self.calls=0

    def run_with_iobinding(self, binding):
        self.calls+=1
        return self.session.run_with_iobinding(binding)


def profile(pattern):
    metadata=json.loads((ROOT/'spatial_cache/deployment.json').read_text())
    options=ort.SessionOptions()
    options.intra_op_num_threads=options.inter_op_num_threads=1
    options.enable_profiling=True
    options.profile_file_prefix=str(ROOT/('profile_'+pattern))
    session=ort.InferenceSession(str(ROOT/'spatial_cache/model.onnx'),options)
    feed={s['input']:np.zeros(s['shape'],np.float32) for s in metadata['states']}
    rng=np.random.default_rng(19)
    for step in range(128):
        features=(np.zeros((1,1,112),np.float32) if pattern=='repeated'
                  else rng.normal(0,.2,(1,1,112)).astype(np.float32))
        outputs=session.run(None,dict(features=features,**feed))
        values=dict(zip((v.name for v in session.get_outputs()),outputs,strict=True))
        feed={s['input']:values[s['output']] for s in metadata['states']}
    path=Path(session.end_profiling())
    events=json.loads(path.read_text())
    operators=Counter(e.get('args',{}).get('op_name') for e in events
                      if e.get('cat')=='Node' and e['name'].endswith('_kernel_time'))
    return dict(events=128,operators=dict(operators),profile_path=str(path))


def main():
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    spec=importlib.util.spec_from_file_location('bench',ROOT/'benchmark.py')
    b=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(b)
    rng=np.random.default_rng(43)
    x=rng.normal(0,.5,(5,256,112)).astype(np.float32)
    x[0]=0
    x[1,:,:104]=x[1,0,:104]
    x[2,:,:52]=x[2,0,:52]
    x[3,:,52:104]=x[3,0,52:104]
    results={}
    for name in ('split_control','spatial_cache','cache_i1','cache_i1_dispatch'):
        baseline=b.load('baseline')
        candidate=b.load(name)
        if name=='cache_i1_dispatch':
            candidate.session=CountSession(candidate.session)
            candidate._hit_session=CountSession(candidate._hit_session)
        error=0.
        for batch in range(5):
            for step,row in enumerate(x[batch]):
                point=DataPoint(100+batch,step,step>=99,row)
                expected=baseline.predict(point)
                actual=candidate.predict(point)
                for a,c in zip(baseline.states,candidate.states[:7]+candidate.states[12:],strict=True):
                    np.testing.assert_allclose(a,c,rtol=1e-4,atol=1e-5)
                if step>=99:
                    np.testing.assert_allclose(actual,expected,rtol=1e-4,atol=1e-5)
                    error=max(error,float(np.max(np.abs(actual-expected))))
        b.invalid_checks(candidate,x[0,0])
        results[name]=dict(passed=True,max_absolute_error=error,
            all_nine_recurrent_states_compared_every_step=True,
            patterns=['all_zero','both_instruments_constant_aux_changes',
                      'i0_constant','i1_constant','all_random'])
        if name=='cache_i1_dispatch':
            assert candidate._hit_session.calls==765
            assert candidate.session.calls==515
            results[name]['cache_hit_session_calls']=candidate._hit_session.calls
            results[name]['full_session_calls']=candidate.session.calls
    profiles={name:profile(name) for name in ('repeated','random')}
    def convolutions(value):
        return sum(count for op,count in value['operators'].items() if 'Conv' in str(op))
    assert convolutions(profiles['repeated'])<convolutions(profiles['random'])
    output=dict(parity=results,branch_execution_profiles=profiles,
                actual_convolution_skipping_confirmed=True)
    (ROOT/'verification.json').write_text(json.dumps(output,indent=2))
    print(json.dumps(output,indent=2))


if __name__=='__main__':
    main()
