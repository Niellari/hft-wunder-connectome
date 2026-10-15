# HFT MICRO: F2 Scaling Experiment v1

## Protocol

This experiment reuses the train-v1 split, F2 feature generator (660 columns),
CatBoost 1.2.10 GPU configuration, seed 42, and the 32-sequence dev partition
from `feature_matrix_v2`.  A is the already saved F2 baseline and was not
retrained.  B--E were trained sequentially on the GTX 1650; each target has
its own CatBoost model with the existing target-wise exact WP early stopping.

The original 128 train sequences are included in the 512- and 2,048-sequence
sets.  The 512 set is nested inside the 2,048 set.  The fixed dev sequences
and the 64 train-role sequences used by the prior independent check are
excluded from the added train sequences.  Per-sequence row samples are nested:
256 is a subset of 1,024, which is a subset of the baseline's unchanged 4,096
steps.  F2 preprocessing parameters are exactly those fitted on the original
128 train sequences; no normalization was refit per configuration.  Selection
outside the fixed dev sequence IDs and protected holdout were not read.

## Results

All values are exact Global Weighted Pearson over the same 636,832 post-warm-up
dev rows.  Delta is against A.

| ID | Train sequences | Rows/sequence | Train rows | Global WP | t0 | t1 | Delta to A | Training wall time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A (saved baseline) | 128 | 4,096 | 524,288 | 0.312812 | 0.329410 | 0.296214 | 0.000000 | 84.53 s |
| B | 512 | 1,024 | 524,288 | 0.364162 | 0.391759 | 0.336564 | +0.051350 | 127.57 s |
| C | 2,048 | 256 | 524,288 | 0.350313 | 0.376347 | 0.324280 | +0.037501 | 134.85 s |
| D | 512 | 4,096 | 2,097,152 | 0.368923 | 0.397047 | 0.340798 | +0.056111 | 366.05 s |
| E | 2,048 | 1,024 | 2,097,152 | 0.354625 | 0.380296 | 0.328954 | +0.041813 | 363.19 s |

The wall times cover the two target fits; feature preparation is recorded
separately in each `metrics.json`.  Train preparation ranged from 223.53 s (B)
to 925.88 s (E).  Peak process RSS recorded after fitting was 3.10--3.84 GiB
for the 524k-row runs and 1.70--1.88 GiB after the 2.1m-row fits; GPU memory
returned to 55 MiB after every run.  Disk-backed train arrays and a shared dev
F2 cache kept all four data sets out of RAM simultaneously.

## Paired Sequence-Cluster Bootstrap

Each comparison has 1,000 paired resamples of the 32 dev `seq_ix` blocks.
Every repeat recomputes the global target-wise weighted moments over the sampled
sequence blocks.  It does **not** average per-sequence correlations.  The
preaggregated implementation was checked against the official
`GlobalAccumulator` on every full prediction set; the maximum reported
equivalence discrepancy is 2.1e-15.

| Comparison | Mean delta | 95% interval | P(delta > 0) |
| --- | ---: | ---: | ---: |
| B - A | +0.051379 | [+0.025046, +0.085457] | 1.000 |
| C - B | -0.013372 | [-0.040572, +0.006391] | 0.149 |
| D - B | +0.004715 | [-0.002051, +0.012134] | 0.914 |
| E - C | +0.004383 | [+0.000766, +0.008429] | 0.992 |
| E - D | -0.013704 | [-0.046341, +0.010583] | 0.183 |

## What This Establishes

- At the fixed 524,288-row budget, spreading rows over 512 sequences (B)
  improves strongly over the 128-sequence baseline (A) on both targets.
- Increasing from 512 to 2,048 sequences while reducing density from 1,024 to
  256 rows/sequence (C versus B) is worse in point estimate and its bootstrap
  interval includes zero.  This does not support a monotonic benefit from more
  sequences at this row budget.
- At 512 sequences, quadrupling rows from 524k to 2.1m (D versus B) has a small
  positive point estimate but the 95% interval crosses zero.
- At 2,048 sequences, quadrupling density from 256 to 1,024 rows/sequence
  (E versus C) is positive in this fixed protocol for both targets.
- At the common 2.1m-row budget, 512 denser sequences (D) exceed 2,048 sparser
  sequences (E) in point estimate, with an interval crossing zero.

The results are consistent with a useful move from the unusually dense
128-sequence baseline toward moderate diversity, and with a possible cost from
making within-sequence sampling too sparse.  They do not identify a pure causal
effect of sequence diversity: sequence count and within-sequence density change
together.  This remains one dev partition, not a selection or protected-holdout
estimate; no claim of saturation beyond these five fixed points is justified.

## Verification and Artifacts

All B--E runs have two `.cbm` models, `dev_predictions.npz`, feature schema,
reused preprocessing parameters, per-target histories, exact metrics, resource
records, and independent rescoring under
`outputs/hft_micro/f2_scaling_v1/runs/`.  A is referenced read-only from
`outputs/hft_micro/feature_matrix_v2/`.

The nested sets, row IDs, data provenance, and code revision are in
`outputs/hft_micro/f2_scaling_v1/experiment_manifest.json`.  The complete
machine-readable scores, bootstrap samples, confidence intervals, and
GlobalAccumulator-equivalence checks are in
`outputs/hft_micro/f2_scaling_v1/comparison.json`.  Large artifacts remain out
of Git.
