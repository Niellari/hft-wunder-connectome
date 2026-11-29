import json
from pathlib import Path

import numpy as np
import torch
from hft.data import SequenceDataset
from hft.models import load_model
from hft.utils import GlobalAccumulator

torch.set_num_threads(4)
torch.set_num_interop_threads(1)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
out = Path(__file__).resolve().parent
batch = next(iter(SequenceDataset(Path('data/valid.parquet'),mask_path=Path('data/valid_mask.parquet'),max_sequences=1)))
model = load_model(out/'best-mini-artifact')
actual = np.load(out/'official-check/actual.npy')[:19901]
paths = {}
model.network.to('cuda')
paths['cuda_chunk512'] = next(model.predict([batch])).predictions[99:]
model.network.to('cpu')
paths['cpu_chunk512'] = next(model.predict([batch])).predictions[99:]
predictor = model.create_predictor()
paths['cpu_step'] = np.stack([predictor.predict_step(x) for x in batch.features])[99:]
network = model.network.double().eval()
state = network.initial_state(1)
parts = []
with torch.inference_mode():
    for start in range(0,20000,512):
        prediction,state = network(torch.from_numpy(batch.features[start:start+512].astype(np.float64))[None],state)
        parts.append(prediction[0].numpy())
paths['cpu_float64_reference'] = np.concatenate(parts)[99:].astype(np.float32)
paths['official_ort'] = actual
scores = {}
for name,values in paths.items():
    full = np.zeros((20000,2),np.float32)
    full[99:] = values
    accumulator = GlobalAccumulator()
    accumulator.add(batch.targets,full,batch.need_prediction & batch.is_scored)
    scores[name] = accumulator.result()['weighted_pearson']
results = {name:dict(max_absolute_error=float(np.abs(values-actual).max()),rms_error=float(np.sqrt(np.mean((values-actual)**2))),strict_allclose=bool(np.allclose(values,actual,rtol=1e-4,atol=1e-5)),wp=scores[name],wp_difference_vs_ort=scores[name]-scores['official_ort']) for name,values in paths.items()}
report = dict(seq_ix=batch.seq_ix,rows=20000,comparison=results,official_environment=dict(python='3.11',onnxruntime='1.23.2'),note='One real batch; full validation CPU ORT score not recomputed.')
(out/'numerical-comparison.json').write_text(json.dumps(report,indent=2,allow_nan=False))
print(json.dumps(report,indent=2))
