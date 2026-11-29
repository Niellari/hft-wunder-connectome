"""Bounded real-data training using the existing fit/evaluation/export APIs."""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from time import perf_counter

from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import OmegaConf
import torch

from hft.data import SequenceDataset
from hft.evaluation.evaluator import evaluate, evaluate_validation
from hft.models import TrainingConfig, load_model
from hft.submission.builder import build_submission

ROOT = Path(__file__).resolve().parent


def write(name, value):
    (ROOT/name).write_text(json.dumps(value,indent=2,allow_nan=False))


def main():
    cfg=OmegaConf.load(ROOT/'config.yaml')
    project=Path(cfg.project_root)
    torch.set_num_threads(cfg.threads)
    torch.set_num_interop_threads(1)
    train=SequenceDataset(project/'data/train.parquet').sample(cfg.train_batches,cfg.train_sample_seed)
    valid=SequenceDataset(project/'data/valid.parquet').sample(cfg.valid_batches,cfg.valid_sample_seed)
    assert not set(train.sequence_ids)&set(valid.sequence_ids)
    with initialize_config_dir(config_dir=str(project/'src/hft/configs'),version_base=None):
        composed=compose(config_name='workflow',overrides=['~models/gru@model',f'+models/deeplob@model={cfg.preset}'])
    model=instantiate(composed.model)
    model.reset_parameters(cfg.training.seed)
    write('manifest.json',dict(train_ids=train.sequence_ids,valid_ids=valid.sequence_ids,
        train_events=cfg.train_batches*20000,valid_events=cfg.valid_batches*20000,
        configuration=OmegaConf.to_container(cfg,resolve=True),architecture=model.architecture,
        model_source_sha256=hashlib.sha256((project/'src/hft/models/deeplob.py').read_bytes()).hexdigest(),
        torch=torch.__version__,cuda_available=torch.cuda.is_available()))
    before=evaluate_validation(model,valid,epoch=0,train_batches_seen=0,artifact=None,scope='limited')
    write('before.json',before)
    print('BEFORE',json.dumps(before),flush=True)
    start=perf_counter()
    model.fit(train,val_data=valid,training=TrainingConfig.from_config(cfg.training),checkpoint_dir=ROOT/'checkpoints')
    training_seconds=perf_counter()-start
    model.save(ROOT/'artifact')
    loaded=load_model(ROOT/'artifact')
    report=evaluate(loaded,valid,split='valid',artifact=str(ROOT/'artifact'))
    write('validation.json',report)
    submission=build_submission(ROOT/'artifact',ROOT/'submission.zip',project_root=project)
    result=dict(before=before,after=report,training_seconds=training_seconds,
        selected_epoch=model.selected_epoch,history=[asdict(item) for item in model.history],
        delta_weighted_pearson=report['weighted_pearson']-before['weighted_pearson'],submission=submission,
        limitations=f'{cfg.train_batches} train batches,{cfg.valid_batches} fixed validation batches,{cfg.training.epochs} epochs; one seed; no hidden-test guarantee')
    write('results.json',result)
    print('RESULT',json.dumps(result),flush=True)


if __name__=='__main__':
    import os
    from datetime import datetime, timezone
    started=datetime.now(timezone.utc).isoformat()
    write('status.json',dict(state='running',pid=os.getpid(),started_utc=started))
    try:
        main()
    except BaseException as error:
        write('status.json',dict(state='failed',pid=os.getpid(),started_utc=started,error=repr(error),finished_utc=datetime.now(timezone.utc).isoformat()))
        raise
    else:
        write('status.json',dict(state='completed',pid=os.getpid(),started_utc=started,finished_utc=datetime.now(timezone.utc).isoformat()))
