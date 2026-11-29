"""CPU runtime probe with random targets; not a trained competition solution."""
from pathlib import Path
from dataclasses import replace
import hashlib,json,time
import numpy as np
from hydra.utils import instantiate
from omegaconf import OmegaConf
from hft.configuration import compose_notebook_config
from hft.data import SequenceDataset
from hft.models.boosting import BoostingTrainingConfig
from hft.submission.builder import build_submission

root=Path.cwd(); run=Path(__file__).resolve().parent
cfg=compose_notebook_config(root/'src/hft/configs','workflow',project_root=root,overrides=['training=boosting','~models/gru@model','+models/boosting@model=v3','training.device=cpu','training.rounds=300','training.max_train_batches=1','training.rows_per_batch=1024','training.threads=2'])
OmegaConf.save(cfg,run/'config.yaml',resolve=True)
model=instantiate(cfg.model)
original=next(iter(SequenceDataset(root/'data/train.parquet',max_sequences=1)))
rng=np.random.default_rng(20261106)
batch=replace(original,targets=rng.normal(0,0.5,size=(20000,2)).astype(np.float32))
started=time.perf_counter()
model.fit([batch],training=BoostingTrainingConfig.from_config(cfg.training))
model.save(run/'artifact')
forest=json.loads(model.booster.save_raw(raw_format='json'))['learner']['gradient_booster']['model']['trees']
assert len(forest)==model.trained_rounds==300
report=build_submission(run/'artifact',run/'micro4-b-v3-runtime-probe-300-rounds.zip',project_root=root)
report.update(purpose='runtime-only probe, NOT model quality evaluation',synthetic_targets=True,target_seed=20261106,real_training_targets_used=False,train_batches=1,train_rows=1024,rounds=model.trained_rounds,features=len(model.feature_names),total_tree_nodes=sum(int(t['tree_param']['num_nodes']) for t in forest),elapsed_seconds=time.perf_counter()-started)
archive=run/'micro4-b-v3-runtime-probe-300-rounds.zip';report['sha256']=hashlib.sha256(archive.read_bytes()).hexdigest()
(run/'result.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2),flush=True)
