# HFT MICRO downstream check of STRUCTURE representations

## Protocol

This is a small, controlled downstream ablation of the completed HFT STRUCTURE
diagnostic at commit `c53e1e6`; its branch was not merged.  The implementation
reads its `dynamics.json` only to freeze the train-discovery residual-graph
edges, common-factor beta coefficients, and large-update thresholds.  These
parameters came from the STRUCTURE train role.  Per-column delta centering and
scaling are fitted only on the existing MICRO train prefix.

The comparison reuses the baseline experiment unchanged: `train-v1`, the
deterministic 256-sequence train prefix, the same 64 fixed selection sequences,
seed `20261015`, one-pass regularized linear model, stride 32, and HFT CORE's
exact `GlobalAccumulator`.  All 1,273,664 post-warmup selection rows are
scored.  The protected holdout was not read.

For each independent sequence, price deltas are `x[t] - x[t-1]`; their first
row is zero, and no state crosses a sequence boundary.  All transformations
are same-row causal.  The graph is used only as stable observed-label grouping:
12 frozen residual-graph edges per STRUCTURE group.  It is not treated as book
adjacency, and no price-volume pairing is used.

## Measured ablation

| Representation | Width | t0 | t1 | Global WP | Delta vs raw | Selection feature prep s | Model inference s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Raw current 112 | 112 | 0.25665 | 0.23145 | **0.24405** | 0.00000 | 2.89 | 1.26 |
| + standardized deltas and large-update masks | 200 | 0.25484 | 0.21719 | 0.23601 | -0.00804 | 3.98 | 2.46 |
| + common-factor residual deltas | 244 | 0.25369 | 0.21565 | 0.23467 | -0.00938 | 4.60 | 2.85 |
| + frozen residual-graph edge aggregates | 292 | 0.25318 | 0.20714 | 0.23016 | -0.01389 | 5.32 | 5.54 |

Feature-preparation and inference times are direct, single-thread CPU timings
over the selection rows; file-read and prediction-compression time is excluded.
The graph variant's compute-only throughput is about 117k rows/s for both
stages combined, nominally about 30 minutes for 212.14M rows before I/O.  It
is rejected despite fitting the nominal 60-minute compute budget because it is
slower and less accurate than raw levels.

## Stability and conclusion

- Update masks/deltas lose on 43/64 sequences; paired median WP delta
  `-0.01246` (IQR `0.03626`).
- Residual deltas lose on 47/64; median `-0.01132` (IQR `0.03204`).
- Graph aggregates lose on 46/64; median `-0.01518` (IQR `0.03467`).

The raw control reproduced the prior Global WP (`0.24405107`) to float
roundoff, so the comparison has the intended common sample, seed and training
procedure.  Re-scoring all saved predictions with a fresh `GlobalAccumulator`
also reproduced every reported t0, t1 and Global WP to float roundoff.

Conclusion: under this fixed, lightweight linear baseline and small approved
budget, none of the tested STRUCTURE representations has additive predictive
value.  The result does not refute structural stability itself: it says that
the frozen delta, residual and graph aggregates did not improve this model on
the fixed selection subset.  No further variants or tuning were run after this
negative predeclared ablation.
