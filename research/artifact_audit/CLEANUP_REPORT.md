# HFT MICRO `.f32` cleanup — 2026-10-17

## Verified deletion

The pre-cleanup inventory contained 106 `.f32` files (87.32 GiB). The
verification tool independently rescored saved `dev_predictions.npz` for 22
completed CatBoost runs and checked their `metrics.json`, `model_t0.cbm`, and
`model_t1.cbm`. It then emitted an exact approval manifest with file size and
mtime checks.

`cleanup_f32.py --delete` removed only the 82 listed run-local prepared matrices
and the scaling dev cache: **68.46 GiB**. It did not delete any `.cbm`, `.npz`,
manifest, fitted preprocessing file, metric or directory. The manifest and
independent score evidence are retained beside this report.

## Remaining active matrices

The post-cleanup snapshot contains 28 `.f32` files (22.28 GiB), all below the
live `wave4_combined_v1` output. Two observed Python processes run
`research.hft_micro.run_wave4_combined` with that output. The runner resumes
from run-local prepared matrices, so these paths remain ACTIVE:

- `hft-micro-wave4-t04_control`
- `hft-micro-wave4-t04_leadlag`
- `hft-micro-wave4-t04_signature`
- `hft-micro-wave4-t06`
- `hft-micro-wave4-t06-provisional-v0`
- `hft-micro-wave4-t07_control`
- `hft-micro-wave4-t07_kernels`

Each listed run has `x_train.f32`, `y_train.f32`, `x_dev.f32`, and `y_dev.f32`.
No older Wave 1–3 or scaling matrix remains.

## Prevention

`.f32` is now explicitly documented as regenerable cache. Future successful
runners must independently rescore their saved predictions, preserve durable
artifacts, then call `hft.artifacts.cleanup_prepared_f32_after_success` to
remove only their own `prepared/*.f32`. The helper refuses unverified or
incomplete runs and never removes models, predictions or metadata.

`.cbm` retention is unchanged. A later model-retention policy may remove a
completed model only after immutable predictions, replay configuration and
preprocessing, plus an approved reconstruction or archival route, are verified.
