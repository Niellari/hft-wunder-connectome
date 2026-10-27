# Windows CatBoost GPU F0 preflight

## Status

Completed as a bounded alternative to the blocked CUDA LightGBM runner.  The
previous LightGBM outcome remains unchanged: its synthetic CUDA smoke works,
but its F0 runner segfaults and was not revisited here.  This preflight used an
isolated Windows Python 3.10 virtual environment with the official
`catboost==1.2.10` Windows wheel; it did not install CUDA, change WSL, read the
protected holdout, train the full matrix, or run MLP.

## Fixed F0 protocol

The runner deterministically selected 128 independent `train-v1` train-role
sequences and 32 independent selection-role dev sequences with seed 42.  It
uses a BLAKE2b ordering recorded in the manifest, 4,096 target-independent
evenly-spaced post-warm-up rows per train sequence (524,288 rows total), and
every post-warm-up dev row (636,832 rows).  F0 is the unchanged 112-column
schema.  The train-only transform requirement is vacuous here: no learned
feature transformation or normalization is applied.

This is a new fixed matrix manifest, rather than the earlier 16/4 LightGBM
smoke or the older 256/64 preliminary baseline.  Its score must not be used as
a direct model-family comparison with either of those differently sampled
experiments.

## GPU verification and measurement

CatBoost was required to use `task_type="GPU"`, `devices="0"`.  The separate
2,048-row synthetic smoke completed eight iterations with finite predictions
and observed GPU memory rising from 21 MiB to 3,197 MiB.  The F0 benchmark then
trained separate `t0` and `t1` regressors for exactly 50 retained trees each.

| Item | Result |
| --- | ---: |
| F0 preparation from Parquet | 5.965 s |
| Fit `t0`, 50 trees | 3.076 s |
| Fit `t1`, 50 trees | 2.982 s |
| Dev prediction `t0` / `t1` | 0.337 s / 0.345 s |
| Process RSS after run | 836 MB |
| Observed GPU peak | 3,195 MiB of 4,096 MiB |
| Remaining VRAM at that observed peak | 901 MiB (22.0%) |

The observed peak leaves approximately the protocol's 20% VRAM safety margin.
The sampler is a point-in-time `nvidia-smi` poller, so the peak is an observed
lower bound, not an allocator-level guarantee.

## Dev result and artifact check

Exact HFT CORE `GlobalAccumulator` scoring over all 32 dev sequences yielded:

| t0 WP | t1 WP | Global WP |
| ---: | ---: | ---: |
| 0.284870 | 0.234839 | 0.259854 |

`dev_predictions.npz` contains sequence ID, row ID, both targets, and both
predictions for every dev row.  A fresh process loaded this NPZ, reconstructed
the full sequence masks, and reproduced all three metrics exactly.  It also
loaded `catboost_t0.cbm` and confirmed 50 trees.  These are a F0 preflight
measurement, not a selection decision or a feature-family conclusion.

## Fixed configuration proposed for the matrix

Use the following unchanged configuration for every planned CatBoost F0--F4
run unless a separately authorized preflight establishes an OOM or correctness
blocker:

```json
{
  "loss_function": "RMSE",
  "task_type": "GPU",
  "devices": "0",
  "iterations": 50,
  "depth": 6,
  "learning_rate": 0.05,
  "random_seed": 42,
  "use_best_model": false,
  "allow_writing_files": false,
  "verbose": false
}
```

At the measured F0 rate, ten serial t0/t1 fits are estimated at 36.26 seconds
(0.60 minutes): one 5.97-second F0 preparation pass plus five observed
t0/t1 fit pairs.  This is an F0-equivalent compute estimate only.  It excludes
feature generation, changed F1--F4 widths, artifact I/O, and any feature-set
specific VRAM increase; it is not a claim that the full matrix will take 0.60
minutes.

## Artifacts

Ignored run artifacts are under
`outputs/hft_micro/catboost_gpu_preflight_v2/`: `preflight.json`, the fixed
`experiment_manifest.json`, append-only `experiments.jsonl`, two `.cbm` model
files, and row-aligned `dev_predictions.npz`. Исторический runner был удалён
вместе с legacy research-каталогом; этот отчёт
сохраняет фактически измеренный результат preflight, а не команду для повторного
запуска.
