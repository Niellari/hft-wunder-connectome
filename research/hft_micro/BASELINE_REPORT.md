# HFT MICRO preliminary causal baselines

## Scope and protocol

This is a bounded preliminary comparison, not a leaderboard estimate.  It uses
the existing `train-v1` split (seed `20261013`), with a deterministic,
extension-stable prefix of 256 independent `train` sequences and a separate,
fixed deterministic subset of 64 `selection` sequences.  Each sequence has
20,000 rows; all `need_prediction` rows after the 99-row warm-up are scored.
The protected holdout was not read.  The row-group index reads only `seq_ix`
identifiers; no holdout feature or target columns are accessed.

All scores use HFT CORE's `GlobalAccumulator`: target-wise clipped weighted
Pearson over all 1,273,664 selection rows, followed by the mean of `t0` and
`t1`.  Model selection below therefore reuses selection and must be treated as
exploratory until a later protected evaluation.

The linear training budget is one pass over 159,232 equally spaced train rows
(stride 32).  Its temporal representation has the current 112 columns plus,
for each lag 1, 4, 16 and 64, the causal difference and prior-window mean/std.
Prior windows end at `t-1`; no feature sees the current future or a later row.

## Measured comparison

| Run | t0 | t1 | Global WP | Train s | 1-thread inference rows/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Linear, current 112, i0+i1 | 0.25665 | 0.23145 | **0.24405** | 16.2 | 213,478 |
| Linear, current + causal temporal, i0+i1 (1456) | 0.22356 | 0.13500 | 0.17928 | 213.6 | 20,238 |
| Linear, causal temporal, i0 + additional only (780) | 0.13469 | 0.12769 | 0.13119 | 92.7 | 40,738 |
| MLP (24 hidden), current 112, i0+i1 | 0.23728 | 0.23230 | 0.23479 | 14.4 | 245,139 |

Every row has a separately persisted model, parameters, exact metric report,
and one prediction NPZ per selection sequence under
`outputs/hft_micro/baseline_v1/runs/`.  A fresh streaming re-score of all
saved predictions reproduced each stored Global WP to floating-point roundoff.

## Observations and limits

1. The current-level linear baseline is the best of this fixed preliminary
   comparison: Global WP `0.24405`, with useful signal for both targets.
   This establishes a reproducible reference, not expected out-of-sample
   performance beyond the fixed selection subset.

2. The specified broad causal temporal expansion decreases Global WP by
   `0.06477` versus current levels.  It loses on 46 of 64 independent
   selection sequences; the paired median change is `-0.05704`.  The decrease
   is especially pronounced for `t1` (`0.23145` to `0.13500`).  Plausible
   explanations include noisy/high-dimensional history features, insufficient
   regularization or training budget, and genuine lack of incremental history
   signal.  This run does not distinguish among them.

3. Consequently, the EDA's contemporaneous price-like associations do not
   survive this particular move from levels to the broad lagged/difference
   representation as a useful forecast improvement.  That is evidence against
   treating those associations as direct predictive proof, not evidence that
   all causal price changes are uninformative: the tested design changes both
   representation width and optimization difficulty.

4. Within the temporal design, adding instrument `i1` improves aggregate WP
   from `0.13119` to `0.17928` (`+0.04809`), and wins on 39/64 sequences
   (paired median `+0.01822`).  This is an additive-value indication under one
   representation, but it is not a clean i1-only test for the stronger raw
   baseline and it has not been confirmed on protected data.

5. The compact MLP did not exceed the raw linear model (`-0.00926` Global WP;
   it wins on 28/64 sequences).  The small one-pass network is therefore not
   evidence that nonlinearity helps under this compute budget.  It should not
   be extrapolated to tuned neural sequence models.

6. Per-sequence dispersion remains substantial: the best baseline has median
   sequence WP `0.23074` and IQR `0.20058`.  Aggregate gains/losses should be
   checked for temporal or regime stability before committing to a feature
   family.

## Next discriminating checks

- Hold the raw 112-level baseline fixed and test a low-dimensional, strongly
  regularized change-only ablation; this separates feature value from the
  1456-dimensional optimization penalty.
- Repeat only pre-declared candidates on the protected holdout once a selection
  decision is made.
- For an i1 conclusion, compare raw current i0-only versus raw current i0+i1
  with identical optimizer settings.
