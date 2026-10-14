# HFT MICRO Train EDA

## Scope and evidence

This is a descriptive EDA, not an evaluation score or a model-selection run.
It used 256 complete independent batches selected deterministically from the
fixed `train` role (8,485 batches total), seed `20261014`. Every selected batch
has 20,000 rows; target distributions and feature plots use every fortieth
post-warm-up row (127,488 rows). Correlations and autocorrelations use all
post-warm-up rows from those 256 batches. `selection` and protected `holdout`
were not read.

The durable shared split is
`C:\Users\79170\Desktop\HFT competition\wunder-connectome\outputs\local\splits\train-v1.json`.
The measured local artifacts are in
`C:\Users\79170\Desktop\HFT competition\wunder-connectome\outputs\hft_micro\eda_train_v2`.

## Material observations

1. **The targets are strongly anti-associated with each other.** The same-row
   Pearson correlation is `-0.7358`; shifting `t1` by 1, 5, 25, 100 or 500
   steps leaves it between `-0.7358` and `-0.7352`. This measures co-movement,
   not a definition of either target. A competing explanation is shared
   normalization or label construction rather than opposing market moves.

2. **Both targets are highly persistent inside an independent batch.** At lag
   1, autocorrelation is `0.9736` for `t0` and `0.9755` for `t1`; at lag 100 it
   remains `0.4887` and `0.5143`; at lag 1,000 it is `0.0734` and `0.0918`.
   This establishes temporal smoothness in labels, but cannot identify their
   forecast horizon or prove a usable causal predictor.

3. **Metric-relevant tail rows are materially more important than their count.**
   Values with absolute target at least 2 form `3.21%` (`t0`) and `3.59%`
   (`t1`) of the sampled rows, yet contribute `9.02%` and `10.08%` of the
   clipped-target weight. Any later analysis based only on unweighted MSE or
   ordinary correlation may miss a meaningful part of Global Weighted Pearson.

4. **The largest contemporaneous univariate associations are i0 price-like
   columns, and most are sign-stable across batches.** For `t0`, `i0_p3` has
   global `r=0.1808`, batch median `0.1318`, and matching sign in `96.1%` of
   batches; `i0_p0` has `r=0.1437` and `96.1%`. For `t1`, `i0_p16` has
   `r=-0.1462` with `94.1%` sign agreement, and `i0_p12` has `r=0.1313` with
   `96.1%`. These are associations only; correlated book representation fields
   may make a single column look important without containing unique signal.

5. **The strongest current-row association weakens with offset and becomes less
   stable across batches.** `i0_p3 -> t0` decreases from `0.1808` at offset 0
   to `0.1243`, `0.1019`, `0.0788`, and `0.0572` at offsets 5, 25, 100, and
   500. This is a diagnostic use of future labels. It must not be encoded as a
   future-dependent model feature. The decay can reflect target persistence,
   common slow state, or direct predictive content; this EDA does not separate
   these explanations.

6. **Instrument i1 has weaker immediate marginal association, but a candidate
   long-offset diagnostic deserves controlled follow-up.** Its largest current
   absolute correlations are `i1_p3 -> t0 = 0.0758` and `i1_dv1 -> t1 =
   0.0620`, below the leading i0 values. `i1_p3 -> t0` is `0.0716` at offset
   100 and 500, but its median per-batch correlation is close to zero and sign
   agreement is only `48.8%` at 100. The pooled effect can therefore be driven
   by heterogeneity or a minority of batches; no lead-lag conclusion is
   established.

7. **The price-like representations are internally redundant, while the two
   instruments are less coupled at the raw-feature level.** Median absolute
   within-group correlation is `0.5178` for i0 price-like and `0.4584` for i1
   price-like columns (maxima `0.9592` and `0.9385`). The median absolute
   i0-price/i1-price correlation is only `0.0652`. This supports group-aware
   regularization or compact representations as hypotheses, not an automatic
   feature-removal decision.

8. **The anonymous names do not validate a literal order-book interpretation.**
   Different `i0_p*` indices have both positive and negative target signs
   (`i0_p3=+0.1808`, `i0_p10=-0.1065` for `t0`; `i0_p16=-0.1462`,
   `i0_p12=+0.1313` for `t1`). The observed redundancy is compatible with an
   encoded book-like representation, but does not prove that an index denotes
   price level, quote side, or increasing depth. The documentation expressly
   withholds that meaning.

9. **Simple linear summaries are incomplete for several leading fields.** On
   the sampled rows, `i0_p3 -> t0` has Pearson `0.1808` and rank correlation
   `0.1971`; `i0_p0 -> t0` has `0.1437` and `0.1795`. Decile summaries contain
   empty bins because some anonymous fields have substantial tied/discrete mass.
   That prevents claiming a smooth monotone response from the present plot and
   motivates tie-aware conditional analysis before imposing transformations.

## Still unknown

- There is no official validation mask in train, so none of these values is an
  official score or a calibrated estimate of leaderboard performance.
- `seq_ix` is shuffled and is not a chronological axis. Between-batch mean
  variation (standard deviations `0.2199` for `t0`, `0.2264` for `t1`) is real
  heterogeneity, but not evidence of time-of-day or regime order.
- The analysis does not identify physical units, order-book side/depth, trade
  direction, or the construction horizon of either target.
- It does not establish feature importance conditional on correlated features.
  Any model-facing conclusion needs causal rolling features and comparison on
  the fixed `selection` role, leaving protected holdout untouched.

## Files

- `summary.json`: all measured aggregates and provenance.
- `top_feature_target.json`: strongest pooled feature-target associations with
  per-batch stability fields.
- `targets.png`, `target_autocorrelation.png`, `feature_target.png`, and
  `future_offsets.png`: compact visual evidence for the observations above.
