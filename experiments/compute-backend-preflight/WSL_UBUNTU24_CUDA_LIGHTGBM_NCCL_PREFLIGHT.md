# WSL2 CUDA LightGBM preflight after NCCL

## Terminal status

`BLOCKED` for the requested F0 throughput measurement.  The CUDA LightGBM build
and a minimal CUDA training path are verified, but the bounded F0 runner
segfaults in `lightgbm.train()` before it can read or train on F0 data.  The
two permitted targeted corrections for this new runner failure were attempted;
the full matrix and MLP were not started.

## Verified environment and build

The command was run only with `wsl.exe -d Ubuntu-24.04`.  It used Python 3.12.3,
CUDA 12.6.85, GCC/G++ 13.3, CMake 3.28.3, NVIDIA driver 560.94, and an idle
4 GiB GTX 1650.  Source was LightGBM tag `v4.7.0` at
`8f7036f03627054d5a54a6f965b13f4b9ff2cb63`, built in the Linux filesystem with
`USE_CUDA=ON`, `CMAKE_CUDA_ARCHITECTURES=75`, CUDA root
`/usr/local/cuda-12.6`, GCC/G++ 13, and shared NCCL.  The installed Python
package reports version `4.7.0`; its `lib_lightgbm.so` has a dynamic
`NEEDED libnccl.so.2` entry.

## Successful CUDA smoke test

A standalone 2,048-by-16 `float32` dataset trained eight rounds with
`device_type="cuda"` and `gpu_device_id=0` and produced finite predictions:

```
SMOKE_OK 8 0.0006300958973247395
```

LightGBM printed the CUDA-specific sparse-feature warning and completed all
eight boosting rounds.  A second 1,024-by-16 smoke test with the runner's
Python logger also completed (`LOGGER_SMOKE_OK 8`), so the package is not the
ordinary CPU wheel and the logger is not the immediate cause.

## F0 benchmark blocker

The historical runner was removed with the legacy research directory. The
intended benchmark was restricted to train-v1 train-role batches and
selection-role batches: 16 training batches
sampled at 4,096 post-warm-up rows each, four dev batches at all valid rows,
112 original F0 features, and 40 CUDA rounds.  It never opens protected
holdout and does not copy the 30 GB parquet file.

The initial full runner crash was localized with `PYTHONFAULTHANDLER=1` to
`lightgbm.basic.Booster.__init__` / `lightgbm.engine.train` at the runner's
eight-round CUDA smoke block.  Two bounded corrections were attempted:

1. pass the same explicit `gpu_device_id=0` used by the successful standalone
   smoke; and
2. remove concurrent `nvidia-smi` polling during `lgb.train` in favour of
   before/after VRAM snapshots, because WSL GPU polling was the only remaining
   concurrent GPU operation in the runner.

Both still segfaulted at `lightgbm.train()` before any F0 arrays, cache, model,
predictions, or timing artifact could be written.  GPU returned to 12 MiB and
0% utilisation after each failure.  The diagnostic log is in the WSL Linux
filesystem at `~/hft-micro-lgbm-cuda-2404/benchmark-v4-faulthandler.log`; it
contains the Python stack above.  No further repair was attempted under the
two-attempt limit.

## Consequence

There is no valid F0 throughput, RAM/VRAM peak, CPU control, or ten-fit time
forecast to report.  The successful smoke is evidence only that the CUDA
library can train a small synthetic dataset; it is not evidence that the
train-v1 F0 pipeline is usable.  No full LightGBM series, MLP run, selection
analysis beyond the fixed dev role, or protected-holdout read occurred.

## Reproduction

Activate `~/.venvs/hft-micro-lgbm-cuda-2404` in `Ubuntu-24.04` and run the
repository runner with its five explicit arguments (`--data`, `--split`,
`--mapping`, `--output`, and `--local-cache`).  The exact bounded interface is
documented in the runner; its source paths are supplied by the local HFT MICRO
worktree rather than hard-coded into the report.
