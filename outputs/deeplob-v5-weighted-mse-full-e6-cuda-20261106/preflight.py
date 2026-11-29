from pathlib import Path
import os,sys,json,hashlib
RUN=Path(__file__).resolve().parent
sys.path.insert(0,str(RUN/'source_snapshot'))
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import torch
from hydra import initialize_config_dir,compose
from omegaconf import OmegaConf
from hft.models import load_model
from hft.models.training import TrainingConfig,check_resume_compatibility,_restore_resume_payload
from hft.data.datasets import SequenceDataset
launch=OmegaConf.load(RUN/'launch-config.yaml');root=Path(launch.project_root)
torch.set_num_threads(4)
with initialize_config_dir(config_dir=str(RUN/'source_snapshot/hft/configs'),version_base='1.3'):
 cfg=compose(config_name='workflow',overrides=['training=gpu','~models/gru@model','+models/deeplob@model=v5',f'project_root={root}',*[f'training.{k}={v}' for k,v in launch.training_overrides.items()]])
config=TrainingConfig.from_config(cfg.training)
checkpoint=Path(launch.resume_from)
before={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in checkpoint.iterdir() if p.is_file()}
model=load_model(checkpoint);state=model._resume_state
assert state.next_epoch==5 and state.next_batch_index==0 and state.train_batches_seen==42428
assert state.continuation_mode=='restore_optimizer' and model._resume_payload is not None
assert state.training_config['loss']=={'name':'weighted_mse'}
assert model.history[-1].validation['weighted_pearson']==0.6692619314542758
assert state.best_epoch == 4 and state.best_score == 0.6692619314542758
assert model._resume_best_weights is not None
train=SequenceDataset(root/cfg.data.train,feature_columns=cfg.data.feature_columns)
valid=SequenceDataset(root/cfg.data.valid,mask_path=(root/cfg.data.valid_mask) if cfg.data.valid_mask else None,feature_columns=cfg.data.feature_columns)
check_resume_compatibility(state,training=config,train_source=train.describe(),validation_source=valid.describe())
assert all(v==state.training_config[k] for k,v in __import__('dataclasses').asdict(config).items() if k!='epochs')
model.network.to('cuda');optimizer=torch.optim.AdamW(model.network.parameters(),lr=config.learning_rate,weight_decay=config.weight_decay)
_restore_resume_payload(model._resume_payload,model.network,optimizer,torch.device('cuda'))
steps=sorted({int(v['step'].item()) for v in optimizer.state.values()})
assert steps==[state.optimizer_steps]
assert before=={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in checkpoint.iterdir() if p.is_file()}
proof=dict(passed=True,model='deeplob/v5',loss=config.loss,resume_from=str(checkpoint),next_epoch=state.next_epoch,total_epochs=config.epochs,optimizer_steps=steps,adamw_rng_restored=True,data_and_training_compatible=True,baseline_epoch=4,baseline_wp=model.history[-1].validation['weighted_pearson'],parent_sha256=before)
(RUN/'preflight.json').write_text(json.dumps(proof,indent=2)+'\n')
print(json.dumps(proof,indent=2),flush=True)
