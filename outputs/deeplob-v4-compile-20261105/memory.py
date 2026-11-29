"""One variant per process for meaningful isolated CUDA allocator peaks."""

import gc
import os
import sys

os.environ["TORCHINDUCTOR_COMPILE_THREADS"] = "1"

import torch
from experiment import (
    CompiledChunk,
    fit_recurrent_batch,
    load,
    recipe,
    selected,
    setup,
    synchronize,
    write,
)

cfg = setup()
mode = sys.argv[1]
network = load(cfg).network.cuda().train()
adapter = None if mode == "eager" else CompiledChunk(network.extra_branch, mode, cfg)
dataset = selected(cfg)
batches = tuple(dataset.select(list(dataset.sequence_ids[: cfg.group_size])))
optimizer = torch.optim.AdamW(network.parameters(), lr=cfg.learning_rate, weight_decay=0)
fit_recurrent_batch(
    network, batches, optimizer=optimizer, training=recipe(cfg), collect_predictions=True
)
optimizer.zero_grad(set_to_none=True)
gc.collect()
synchronize()
torch.cuda.empty_cache()
baseline = torch.cuda.memory_allocated() / 1024**2
torch.cuda.reset_peak_memory_stats()
result = fit_recurrent_batch(
    network, batches, optimizer=optimizer, training=recipe(cfg), collect_predictions=True
)
synchronize()
write(
    f"{mode}-memory.json",
    dict(
        baseline_allocated_mib=baseline,
        peak_allocated_mib=torch.cuda.max_memory_allocated() / 1024**2,
        peak_reserved_mib=torch.cuda.max_memory_reserved() / 1024**2,
        scope="one model and optimizer; warm graph pools retained; CUDA context excluded",
    ),
)
