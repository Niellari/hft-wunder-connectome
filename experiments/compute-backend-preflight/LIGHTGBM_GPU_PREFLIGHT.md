# LightGBM GPU preflight

## Status

**Blocked before the 10-run feature matrix.** The assigned backend requires
LightGBM OpenCL GPU (`device_type="gpu"`) on the NVIDIA GTX 1650.  The GPU was
present and idle (4,096 MiB total, 0 MiB in use), but the official PyPI
LightGBM 4.7.0 wheel failed before its first boosting round:

```text
GPU Tree Learner was not enabled in this build.
Please recompile with CMake option -DUSE_GPU=1
```

No source build was attempted and no CPU LightGBM series was run, per the
assigned stop condition. The temporary package addition was removed, so the
shared dependency set and lockfile retain no unusable CPU-only LightGBM change.

## Measured preflight

The smoke used real F0 data from the fixed `train-v1` train role, with the
specified deterministic `seed=42`: 16 train batches with 4,096 evenly sampled
post-warmup rows each and four independent dev batches with all post-warmup
rows. It requested `device_type="gpu"`, `max_bin=63`, and 40 rounds; the
backend error occurred while constructing the GPU learner, so zero rounds were
completed and there is no valid GPU-fit duration from which to forecast ten
fits.

Separately, the same real F0 smoke measured the mandatory wall-clock CPU
portion: reading 65,536 train rows and 79,604 dev rows plus both
`Dataset.construct()` calls took 1.260 s. Scaling only this measured lower
bound from the 16/4 smoke to the specified 128/32 dataset and ten fits gives
100.8 s. This excludes feature engineering and all boosting time, and is not a
substitute for a GPU-series estimate.

The full matrix, MLP stage, selection, and protected holdout were not run.
The local machine-readable record is
`outputs/hft_micro/feature_matrix_v1/experiments.jsonl`.
