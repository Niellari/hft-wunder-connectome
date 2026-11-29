"""Compare update costs on the same cached group after CUDA warm-up."""

import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pyarrow as pa
import torch
from omegaconf import OmegaConf
from run import GRUModel, LossController, SequenceDataset, TrainingConfig, training_module

OUT = Path(__file__).resolve().parent


def main() -> None:
    """Measure actual updates with equal cached inputs, warm-up and CUDA sync."""
    cfg = OmegaConf.load(OUT / "config.yaml")
    torch.set_num_threads(cfg.runtime.torch_threads)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    pa.set_cpu_count(cfg.runtime.arrow_cpu_threads)
    pa.set_io_thread_count(cfg.runtime.arrow_io_threads)
    batches = tuple(SequenceDataset(Path(cfg.project_root) / cfg.data.train, max_sequences=32))
    training = TrainingConfig(**OmegaConf.to_container(cfg.training))
    results = []
    for name in ("mse", "weighted_mse", "mixed_50"):
        model = GRUModel(**OmegaConf.to_container(cfg.model))
        model.reset_parameters(training.seed)
        model.network.to("cuda").train()
        optimizer = torch.optim.AdamW(model.network.parameters(), lr=training.learning_rate)
        training_module._experiment_loss = LossController(name, cfg, 10607)
        measurements = []
        for index in range(11):
            torch.cuda.synchronize()
            start = perf_counter()
            result = model.fit_batch(
                batches, optimizer=optimizer, training=training, collect_predictions=True
            )
            torch.cuda.synchronize()
            elapsed = perf_counter() - start
            assert result.statistics.updates == 79
            if index >= 3:
                measurements.append(elapsed)
        results.append(
            dict(
                variant=name,
                measured_groups=8,
                warmup_groups=3,
                group_batches=32,
                median_group_seconds=float(np.median(measurements)),
                min_group_seconds=min(measurements),
                max_group_seconds=max(measurements),
                median_updates_per_second=79 / float(np.median(measurements)),
            )
        )
    report = dict(
        scope=(
            "Cached CPU batches; includes CPU-to-GPU transfers, backward, clipping, "
            "AdamW and statistics; excludes Parquet reads and validation. "
            "Same group reused. Timing only, no quality claim."
        ),
        variants=results,
    )
    (OUT / "benchmark.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
