"""Benchmark complete training groups, Parquet reads and normal diagnostics."""
import gc
import json
import statistics
import sys
from pathlib import Path
from time import perf_counter

from omegaconf import OmegaConf

out = Path(__file__).resolve().parent
cfg = OmegaConf.load(out / 'config.yaml')
root = Path(cfg.project_root)
sys.path.insert(0, str(root / cfg.training_source))

import pyarrow as pa
import torch
from hft.data import SequenceDataset
from hft.models.gru import GRUModel
from hft.models.training import TrainingConfig, iter_training_groups
from hft.models.progress import TrainingProgress
from hft.scripts.workflows import write_report

torch.set_num_threads(cfg.runtime.torch_threads)
torch.set_num_interop_threads(cfg.runtime.torch_interop_threads)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
pa.set_cpu_count(cfg.runtime.arrow_cpu_threads)
pa.set_io_thread_count(cfg.runtime.arrow_io_threads)
assert torch.cuda.is_available()
data = SequenceDataset(root / cfg.train, max_sequences=cfg.sample_batches)
warm_batches = tuple(data)
results = []
for round_index, order in enumerate(cfg.orders):
    for batch_size in order:
        gc.collect()
        torch.cuda.empty_cache()
        training = TrainingConfig(device='cuda', batch_size=batch_size, chunk_length=cfg.chunk_length,
                                  learning_rate=cfg.learning_rate, seed=cfg.seed,
                                  log_every_sequences=128, loss={'name':cfg.loss})
        model = GRUModel(hidden_size=128, num_layers=2)
        model.network.to('cuda').train()
        model.reset_parameters(cfg.seed)
        optimizer = torch.optim.AdamW(model.network.parameters(),lr=cfg.learning_rate,weight_decay=0)
        model.fit_batch(warm_batches[:batch_size],optimizer=optimizer,training=training,epoch=1)
        model.reset_parameters(cfg.seed)
        del optimizer
        optimizer = torch.optim.AdamW(model.network.parameters(),lr=cfg.learning_rate,weight_decay=0)
        progress = TrainingProgress(training,emit=False)
        progress.start_epoch(1)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        started = perf_counter()
        for group in iter_training_groups(data,batch_size):
            for batch in group: model.validate_batch(batch)
            result = model.fit_batch(group,optimizer=optimizer,training=training,collect_predictions=True,epoch=1)
            progress.add_batch(group,result)
            del result
        torch.cuda.synchronize()
        elapsed = perf_counter()-started
        result = dict(round=round_index,batch_size=batch_size,elapsed_seconds=elapsed,
                      batches_per_second=cfg.sample_batches/elapsed,
                      rows_per_second=cfg.sample_batches*20000/elapsed,
                      optimizer_steps=progress.total.updates,
                      peak_allocated_mb=torch.cuda.max_memory_allocated()/1e6,
                      peak_reserved_mb=torch.cuda.max_memory_reserved()/1e6)
        results.append(result)
        print(json.dumps(result),flush=True)
        del model,optimizer,progress,group
summary=[]
for batch_size in sorted({r['batch_size'] for r in results}):
    items=[r for r in results if r['batch_size']==batch_size]
    summary.append(dict(batch_size=batch_size,median_rows_per_second=statistics.median(r['rows_per_second'] for r in items),
                        median_seconds=statistics.median(r['elapsed_seconds'] for r in items),
                        peak_allocated_mb=max(r['peak_allocated_mb'] for r in items),
                        peak_reserved_mb=max(r['peak_reserved_mb'] for r in items),optimizer_steps=items[0]['optimizer_steps']))
fastest=max(r['median_rows_per_second'] for r in summary)
chosen=min(r['batch_size'] for r in summary if r['median_rows_per_second']>=.95*fastest and r['peak_reserved_mb']<.8*torch.cuda.get_device_properties(0).total_memory/1e6)
write_report(out/'report.json',dict(configuration=OmegaConf.to_container(cfg,resolve=True),
                                  gpu=torch.cuda.get_device_name(0),torch=torch.__version__,
                                  measured_scope='Parquet input, validation, training, prediction copies, both normal training metric accumulators; excludes mini/full validation and checkpoint publication',
                                  cold_full_dataset_runtime_verified=False,results=results,summary=summary,selected_batch_size=chosen,
                                  selection_rule='smallest group within5percent of fastest median, with80percent VRAM ceiling'))
print(json.dumps(dict(summary=summary,selected_batch_size=chosen)),flush=True)
