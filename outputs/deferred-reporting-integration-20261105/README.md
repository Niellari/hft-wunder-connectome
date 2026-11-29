# Deferred CUDA reporting integration — 2026-11-05

Implemented in `src/hft/models/training.py`: detached statistics and predictions are copied to CPU at the end of each group. CPU path, optimizer math, checks, reporting order, checkpoint schema and inference remain unchanged. No configuration switch.

## Verification

- Regression: RED 2 expected failures before implementation; GREEN 2 passes after.
- Full CPU suite: 386 passed, 25 CUDA cases skipped. Initial process received SIGTERM at 87%; complete retry exited 0.
- CUDA compatibility selection: 30 passed (includes 25 CUDA-dependent cases plus 5 CPU-compatible names).
- 411 collected cases covered across CPU and CUDA runs.
- Real DeepLOB: exact predictions/statistics and every-step parameter/gradient/AdamW hashes on CPU (one full batch) and CUDA (32 full batches), 79 updates each.
- Real GRU: same exact checks on CUDA, 32 full batches, 79 updates.
- Changed Python paths pass Ruff and formatting; git diff --check passes.
- Independent read-only review: no Critical/Important findings; missing GRU proof was added.

## Timing and memory

Short isolated paired smoke: 1,280,000 real events per pass, 3 repeats; final reporting flush included. Median 4.251636 → 4.200677 seconds, 1.20% reduction. This measures the training helper, not whole-run speed. Data loading, warmup/compilation and outer metrics/validation/checkpoint are excluded.

For a group of 32 batches, prediction buffer is 4.88 MiB VRAM. Observed peak allocation delta: 6.19 MiB; reserved memory unchanged at 298 MiB. Two variant models were resident; the raw benchmark memory_scope label mentioning four is inherited from the old protocol. No prediction buffer when collect_predictions=False.

Detailed evidence: verification.json, benchmark.json, cpu-probe.json, cuda-probe.json, gru/cuda-probe.json, source manifests, test logs, review.md, process-evidence.
