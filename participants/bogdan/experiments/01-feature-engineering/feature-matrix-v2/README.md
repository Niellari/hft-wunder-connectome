# Feature Matrix v2

**Question.** Which causal feature family is useful before later series?

**Protocol.** 128 train / 32 fixed dev sequences, seed 42, post-warm-up exact
Global WP; CatBoost target-wise fits and compact MLP comparison.

| Variant | Global WP | t0 | t1 |
|---|---:|---:|---:|
| CatBoost F0 | 0.268277 | 0.297792 | 0.238762 |
| CatBoost F2 | 0.312812 | 0.329410 | 0.296214 |

F2 was selected as the useful causal family. All individual CatBoost and MLP
runs are in `registry/runs.jsonl`; detailed measured variants, commands and
artifacts are retained in the [compatible report](../../../../../research/hft_micro/FEATURE_MATRIX_V2_REPORT.md).

Runner: `uv run python participants/bogdan/scripts/run_experiment.py --series feature-matrix-v2`.
