import json, time
from pathlib import Path
import numpy as np
from hft.models.gru import PretrainedGRUModel
from hft.data import SequenceDataset
model=PretrainedGRUModel('wnn_connectome_starterpack/baseline/baseline.onnx')
predictor=model.create_predictor(raw=True)
session=predictor.session
batch=next(iter(SequenceDataset(Path('data/valid.parquet'),mask_path=Path('data/valid_mask.parquet'),max_sequences=1)))
features=batch.features

def plain():
    state=[np.zeros((1,1,128),np.float32) for _ in range(2)]
    values=[]
    start=time.perf_counter()
    for x in features:
        pred,*state=session.run(None,dict(features=x.reshape(1,1,112),hidden_0=state[0],hidden_1=state[1]))
        values.append(pred[0,0].copy())
    return time.perf_counter()-start,np.stack(values),state

def bound():
    predictor.reset()
    values=[]
    start=time.perf_counter()
    for x in features:
        values.append(predictor.predict_step(x))
    return time.perf_counter()-start,np.stack(values),[v.copy() for v in predictor.states]
results=[]
for funcs in [(plain,bound),(bound,plain),(plain,bound)]:
    pair={}
    for f in funcs:
        elapsed,values,state=f()
        pair[f.__name__]=dict(elapsed_seconds=elapsed,events_per_second=len(features)/elapsed)
        if f is plain: ref,rs=values,state
        else: opt,os=values,state
    np.testing.assert_array_equal(ref,opt)
    for a,b in zip(rs,os,strict=True): np.testing.assert_array_equal(a,b)
    results.append(pair)
report=dict(source_sha256=model.source_sha256,rows=len(features),seq_ix=batch.seq_ix,results=results,exact_predictions_and_states=True)
Path('outputs/gru-v3-calibrated-20261106/benchmark.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report))
