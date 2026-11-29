from pathlib import Path
import sys,os,json
RUN=Path(__file__).resolve().parent
sys.path.insert(0,str(RUN/'source_snapshot'))
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import torch,pyarrow as pa
from hydra import initialize_config_dir,compose
from omegaconf import OmegaConf
from hft.scripts.workflows import train_from_config
from hft.models import load_model
from hft.submission.builder import build_submission
root=RUN.parents[1]
torch.set_num_threads(4);torch.set_num_interop_threads(1);pa.set_cpu_count(4);pa.set_io_thread_count(2)
torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
with initialize_config_dir(config_dir=str(RUN/'source_snapshot/hft/configs'),version_base='1.3'):
 cfg=compose(config_name='workflow',overrides=['training=gpu','~models/gru@model','+models/deeplob@model=v6',f'project_root={root}','data.max_sequences=1','training.epochs=1','training.chunk_length=256','training.batch_size=32','training.learning_rate=0.0003','training.log_every_sequences=0','training.loss.name=weighted_mse','model.feature_compile=off',f'outputs.artifact={RUN}/smoke/artifact',f'outputs.checkpoints={RUN}/smoke/checkpoints'])
artifact=train_from_config(cfg)
loaded=load_model(artifact)
assert len(loaded.history)==1
assert loaded.architecture["use_fast_head"] is True
assert len(loaded.network.initial_state(1)) == 7
assert loaded.network.fast_head[-1].weight.detach().abs().sum() > 0
assert loaded.history[0].validation['blocks']==1
assert loaded.resolved_config['training']['loss']=={'name':'weighted_mse'}
checkpoint=load_model(RUN/'smoke/checkpoints/batch-0000000001')
assert checkpoint._resume_state.next_epoch==2
assert checkpoint._resume_state.training_config['loss']=={'name':'weighted_mse'}
assert checkpoint._resume_payload is not None
report=build_submission(artifact,RUN/'smoke/submission.zip',project_root=root)
assert report['isolated_check']
proof=dict(passed=True,model='deeplob/v6',loss='weighted_mse',train_batches=1,validation_batches=1,cuda=True,checkpoint_loaded=True,optimizer_rng_saved=True,artifact_loaded=True,submission=report)
(RUN/'preflight.json').write_text(json.dumps(proof,indent=2)+'\n')
print('PREFLIGHT PASS',json.dumps(proof),flush=True)
