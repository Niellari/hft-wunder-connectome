# F2 scaling v1

**Question.** At fixed/rebalanced row budgets, how do sequence diversity and
within-sequence density affect F2 CatBoost?

**Protocol.** Shared F2 preprocessing; fixed 32-sequence dev (636,832 scored
rows); seed 42. A is the saved Feature Matrix F2 baseline.

| ID | Train sequences × rows | Global WP | t0 | t1 | Delta A |
|---|---:|---:|---:|---:|---:|
| A | 128 × 4,096 | 0.312812 | 0.329410 | 0.296214 | 0.000000 |
| B | 512 × 1,024 | 0.364162 | 0.391759 | 0.336564 | +0.051350 |
| C | 2,048 × 256 | 0.350313 | 0.376347 | 0.324280 | +0.037501 |
| D | 512 × 4,096 | 0.368923 | 0.397047 | 0.340798 | +0.056111 |
| E | 2,048 × 1,024 | 0.354625 | 0.380296 | 0.328954 | +0.041813 |

B-A paired 95% CI is [+0.025046, +0.085457]; D-B crosses zero. Therefore B,
not D, remains the operational reference. See [full report](../../../../../research/hft_micro/F2_SCALING_REPORT.md), its metrics/manifests, and `runs.jsonl`.
