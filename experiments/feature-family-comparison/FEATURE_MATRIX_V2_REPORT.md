# HFT MICRO feature matrix v2

## Protocol and verification

This completed the assigned 5 x 2 matrix on one fixed manifest: 128 train-role
and 32 fixed dev-role independent sequences from `train-v1`, seed 42, 4,096
target-independent post-warm-up train rows per sequence, and every post-warm-up
dev row (636,832 rows).  The protected holdout was not read.  Every result uses
the exact HFT CORE `GlobalAccumulator`; a fresh process reloaded every stored
prediction NPZ and reproduced all reported t0, t1, and Global WP values.

All feature sets retain the raw 112 columns.  F1 adds train-standardized
price-like fields and within documented bid/ask group residuals; F2 adds
sequence-local causal price deltas/EMAs and volume/trade deltas/EMAs; F3 adds
documented bid/ask volume and trade aggregates without level adjacency or OFI;
F4 adds train-normalized i0/i1 price-change interactions.  No transformation
uses a future row or crosses a sequence boundary.

CatBoost used GPU target-wise exact WP for early stopping, depth 6,
learning-rate 0.05, at most 500 trees and patience 50.  MLP uses the assigned
three 512-unit LayerNorm/GELU layers, AdamW and exact dev Global WP early
stopping.  A measured widest-F2 throughput preflight selected batch 16,384 for
every MLP run; observed peak was 389 MiB.  The original F1 MLP process was
interrupted after saving a checkpoint but before metrics; its checkpoint remains
preserved and the completed, same-configuration run has the unique `resume1`
ID below.

## Results

| Family | Set | Features | t0 WP | t1 WP | Global WP | Delta vs F0 | Train s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CatBoost GPU | F0 | 112 | 0.29779 | 0.23876 | 0.26828 | 0.00000 | 33.3 |
| CatBoost GPU | F1 | 200 | 0.29032 | 0.23269 | 0.26151 | -0.00677 | 38.4 |
| CatBoost GPU | F2 | 660 | 0.32941 | 0.29621 | 0.31281 | +0.04454 | 84.5 |
| CatBoost GPU | F3 | 184 | 0.29586 | 0.23868 | 0.26727 | -0.00101 | 31.9 |
| CatBoost GPU | F4 | 132 | 0.30371 | 0.23876 | 0.27123 | +0.00296 | 36.1 |
| MLP GPU | F0 | 112 | 0.29850 | 0.22800 | 0.26325 | 0.00000 | 65.9 |
| MLP GPU | F1 | 200 | 0.27950 | 0.24322 | 0.26136 | -0.00189 | 79.0 |
| MLP GPU | F2 | 660 | 0.29920 | 0.26086 | 0.28003 | +0.01678 | 104.0 |
| MLP GPU | F3 | 184 | 0.28687 | 0.24959 | 0.26823 | +0.00498 | 82.4 |
| MLP GPU | F4 | 132 | 0.28405 | 0.21931 | 0.25168 | -0.01157 | 76.2 |

## Interpretation

1. F2 improves both model families, with a considerably larger CatBoost gain.
   This supports the limited claim that this predeclared causal history family
   has additive value on this fixed dev sample; it does not isolate which lag,
   delta, EMA, or group drives the effect.
2. F1 is negative for both families.  The result weighs against this particular
   stationary/residual representation, not against all relative price features.
3. F3 is neutral for CatBoost and modestly positive for MLP, so its effect is
   not consistent across the two fixed training procedures.  F4 shows the
   opposite pattern: small CatBoost gain and MLP loss.  Neither supplies a
   cross-family robust conclusion.
4. MLP F2 improves chiefly through t1, while CatBoost F2 improves both targets.
   This difference could be architectural sensitivity, optimization, or visible
   dev-sample variation; the matrix does not establish its cause.
5. Possible next hypotheses, not run here: ablate compact subfamilies of F2;
   repeat only predeclared winners on a protected evaluation; and compare model
   errors row-by-row using the saved aligned prediction NPZs before considering
   ensembles.

## Artifacts

Large artifacts remain outside Git at `outputs/hft_micro/feature_matrix_v2/`:
the manifest, train-only parameters, JSONL ledger, ten completed run folders,
models/checkpoints, histories, and row-aligned dev predictions.  The runner is
`research/hft_micro/run_feature_matrix.py`.
