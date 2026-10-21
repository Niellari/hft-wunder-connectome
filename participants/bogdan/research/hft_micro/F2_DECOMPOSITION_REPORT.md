# HFT MICRO: F2 decomposition

## Protocol

This cycle reuses the completed feature-matrix-v2 CatBoost GPU protocol without
retraining F0 or F2: seed 42, the fixed 128 train / 32 dev sequence manifest,
the same sampled training rows, train-only fitted preprocessing, and exact
global weighted Pearson evaluation.  F2-PD, F2-P, and F2-VT are strict
subsets of the existing F2 implementation; no formula or normalization was
changed.  The dev set contains 636,832 post-warm-up rows in 32 whole
sequences.  Neither selection nor the protected holdout was read.

## Dev ablation

| Representation | Global WP | t0 | t1 | Delta to F0 |
| --- | ---: | ---: | ---: | ---: |
| F0 | 0.268277 | 0.297792 | 0.238762 | 0.000000 |
| F2-PD: price differences | 0.269786 | 0.300810 | 0.238762 | +0.001509 |
| F2-P: price differences + price EMA | 0.294810 | 0.326073 | 0.263548 | +0.026533 |
| F2-VT: volume/trade differences + EMA | 0.303173 | 0.326754 | 0.279593 | +0.034896 |
| F2: complete | 0.312812 | 0.329410 | 0.296214 | +0.044535 |

The predeclared compact-choice rule (highest dev Global WP among F2-PD,
F2-P, and F2-VT) selected **F2-VT** before the independent check.

## Sequence-cluster bootstrap

The paired bootstrap resampled the 32 independent `seq_ix` blocks 1,000 times
with replacement.  Every repeat recomputed the global metric over the selected
blocks; it did not average individual-sequence correlations.

| Variant vs F0 | Mean Global-WP delta | 95% interval | P(delta > 0) |
| --- | ---: | ---: | ---: |
| F2-PD | +0.001357 | [-0.002452, +0.005892] | 0.722 |
| F2-P | +0.026960 | [+0.014721, +0.041106] | 1.000 |
| F2-VT | +0.035375 | [+0.022002, +0.049845] | 1.000 |
| F2 | +0.044976 | [+0.026633, +0.066068] | 1.000 |

Thus the useful F2 effect is not consistent with being caused solely by a few
dev sequences under this resampling diagnostic.  Price differences alone have
an interval crossing zero; price EMA and volume/trade temporal terms each add
useful information under the fixed protocol.  The full F2 remains stronger
than the selected compact subset on this dev partition.

## One-time independent train-role check

After selection, saved F0, F2, and F2-VT models were evaluated once on 64 new
whole sequences from the train role, excluding all 128 matrix-train and 32-dev
sequences.  No model, preprocessing parameter, or choice was fit on these
sequences.  This check has 1,273,664 post-warm-up rows.

| Saved model | Global WP | t0 | t1 | Delta to F0 |
| --- | ---: | ---: | ---: | ---: |
| F0 | 0.294907 | 0.267976 | 0.321837 | 0.000000 |
| F2-VT | 0.319307 | 0.301983 | 0.336631 | +0.024400 |
| F2 | 0.325270 | 0.311374 | 0.339166 | +0.030363 |

The ordering F2 > F2-VT > F0 persisted in this one-time check.  Absolute
scores and target balance changed, so this is evidence of transfer to these
new train-role sequences, not a claim of stationarity or a protected-holdout
estimate.

## Verification and artifacts

Independent rescoring of every saved NPZ using `GlobalAccumulator` matched
the stored values.  All five dev NPZs have identical `seq_ix`,
`step_in_seq`, and target arrays.  Per-run models, schemas, fitted parameters,
metrics, histories, and prediction files are under
`outputs/hft_micro/f2_decomposition_v1/` (intentionally outside Git).

The machine-readable comparison and bootstrap draws are in
`outputs/hft_micro/f2_decomposition_v1/dev_comparison.json`; the independent
sequence IDs, prediction paths, and rescoring records are in
`outputs/hft_micro/f2_decomposition_v1/independent/independent_check.json`.

## Limits

This is a fixed-model, fixed-split ablation, not proof of a particular market
interpretation for anonymous columns.  It does not isolate individual EMA
horizons, distinguish volume from trade terms within F2-VT, or establish an
effect on selection/protected holdout.  Those questions require a separately
authorized series.
