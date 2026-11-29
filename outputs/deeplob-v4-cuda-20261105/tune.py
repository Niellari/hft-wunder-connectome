"""Verify CUDA training and compare identical real-data chunk updates."""
from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path
from statistics import median
from time import perf_counter
import sys

from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
import numpy as np
from omegaconf import OmegaConf
import torch

from hft.data import SequenceDataset
from hft.models import TrainingConfig, load_model

ROOT=Path(__file__).resolve().parent
PROJECT=ROOT.parents[1]


def main():
    cfg=OmegaConf.load(ROOT/'tuning-config.yaml')
    torch.set_num_threads(cfg.threads)
    torch.set_num_interop_threads(1)
    assert torch.cuda.is_available(), 'CUDA unavailable in this environment'
    torch.backends.cudnn.allow_tf32=cfg.allow_tf32
    torch.backends.cuda.matmul.allow_tf32=cfg.allow_tf32
    torch.manual_seed(cfg.seed)
    with initialize_config_dir(config_dir=str(PROJECT/'src/hft/configs'),version_base=None):
        composed=compose(config_name='workflow',overrides=['~models/gru@model',f'+models/deeplob@model={cfg.preset}','training=gpu'])
    model=instantiate(composed.model)
    model.reset_parameters(cfg.seed)
    batches=list(SequenceDataset(PROJECT/'data/train.parquet',max_sequences=cfg.train_batches))
    raw=np.stack([b.features[:cfg.chunk_length] for b in batches])
    target=np.stack([b.targets[:cfg.chunk_length] for b in batches])
    cpu=model.network.eval()
    gpu=deepcopy(cpu).cuda().eval()
    with torch.inference_mode():
        x=torch.from_numpy(raw)
        expected,reference=cpu(x,cpu.initial_state(len(raw)))
        actual,state=gpu(x.cuda(),gpu.initial_state(len(raw)))
        torch.cuda.synchronize()
        torch.testing.assert_close(actual.cpu(),expected,rtol=1e-4,atol=1e-5)
        for a,b in zip(state,reference,strict=True):
            torch.testing.assert_close(a.cpu(),b,rtol=1e-4,atol=1e-5)
    del gpu
    results=[]
    for size in cfg.batch_sizes:
        for device in ('cpu','cuda'):
            network=deepcopy(model.network).to(device).train()
            optimizer=torch.optim.AdamW(network.parameters(),lr=cfg.learning_rate)
            indices=np.arange(size)%len(raw)
            # Raw input stays on CPU until the step, as in the existing training loop.
            host_x=torch.from_numpy(raw[indices])
            host_y=torch.from_numpy(target[indices])
            seconds=[]
            if device=='cuda': torch.cuda.reset_peak_memory_stats()
            for step in range(cfg.warmup_steps+cfg.repeats):
                if device=='cuda': torch.cuda.synchronize()
                start=perf_counter()
                inputs,targets=host_x.to(device),host_y.to(device)
                output,_=network(inputs,network.initial_state(size))
                loss=(output[:,99:]-targets[:,99:]).square().mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(network.parameters(),1.)
                optimizer.step()
                if device=='cuda': torch.cuda.synchronize()
                duration=perf_counter()-start
                assert torch.isfinite(loss)
                assert all(p.grad is None or torch.isfinite(p.grad).all() for p in network.parameters())
                if step>=cfg.warmup_steps: seconds.append(duration)
            row=dict(device=device,batch_size=int(size),chunk_length=int(cfg.chunk_length),
                seconds=seconds,median_seconds=median(seconds),events_per_second=size*cfg.chunk_length/median(seconds),
                peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20 if device=='cuda' else None,
                peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20 if device=='cuda' else None)
            results.append(row)
            print(json.dumps(row),flush=True)
            del network,optimizer
            if device=='cuda': torch.cuda.empty_cache()
    smoke_result=json.loads((ROOT/'results.json').read_text())['smoke']
    result=dict(python=sys.version,torch=torch.__version__,cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(),cuda_available=True,configuration=OmegaConf.to_container(cfg,resolve=True),
        real_batch_ids=[b.seq_ix for b in batches],forward_all_state_parity=True,benchmarks=results,
        smoke=smoke_result,
        limitations='Chunk microbenchmark; sizes16/32 repeat four real input rows along batch dimension; original CPU training continues concurrently, so comparative timing is provisional. Validation remains CPU. No GPU speed guarantee.')
    (ROOT/'tuning-results.json').write_text(json.dumps(result,indent=2))
    print('SMOKE',json.dumps(result['smoke']),flush=True)


if __name__=='__main__':
    main()
