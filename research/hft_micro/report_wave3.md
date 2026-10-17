# HFT MICRO Wave 3: Alternative Temporal Representations

Fixed F2 scaling-B protocol: 512 train sequences x 1,024 rows, fixed 32 dev
sequences, seed 42, CatBoost GPU and F2-B Global WP 0.364161940. All completed
runs have model_t0/model_t1, aligned dev NPZ predictions, fitted parameters,
history, independent exact rescore and 1,000-repeat seq-cluster bootstrap.
Selection, holdout and Stage 0 reserve were not read.

| ID | Global WP | delta to F2-B | 95% cluster CI |
|---|---:|---:|---:|
| T01-128 | 0.365120 | +0.000958 | [-0.004332, +0.005790] |
| T01-512 | 0.356990 | -0.007172 | [-0.020364, +0.004120] |
| T01-2048 | 0.357461 | -0.006701 | [-0.017908, +0.003195] |
| T01-near | 0.357121 | -0.007041 | [-0.013312, -0.001893] |
| T02-event | 0.352160 | -0.012002 | [-0.027520, -0.000090] |
| T02-row control | 0.366632 | +0.002470 | [+0.000149, +0.005301] |
| T03-CUSUM | 0.355220 | -0.008942 | [-0.016609, -0.003231] |
| T03-local control | 0.365754 | +0.001592 | [-0.006298, +0.011435] |
| T05-Haar | 0.366903 | +0.002741 | [-0.003363, +0.009176] |
| T05-stats control | 0.364150 | -0.000012 | [-0.008083, +0.007776] |
| T09-recurrence | 0.365520 | +0.001358 | [-0.004050, +0.007809] |
| T09-shuffled-state control | 0.369344 | +0.005182 | [-0.001335, +0.012939] |

## Conclusions

- The tested far-history variants do not establish incremental value above F2.
  T01-near is materially negative; T01-512/2048 have negative point estimates.
- Event-selected history is worse than both F2-B and the row-lag control. The
  positive row control prevents attributing its small gain to event time.
- CUSUM is negative while local innovation is inconclusive. This does not
  support the specified causal change-point detector on this dev sample.
- Haar has a positive point estimate over ordinary rolling stats, but its
  interval crosses zero; it is a candidate, not confirmed signal.
- Recurrence does not beat its shuffled-state control, so no information may
  be attributed to the chosen recurrence construction.
- T06 was completed under the subsequent combined Wave 4 task with an
  amortized-linear streaming implementation and its own reference checks. Its
  result is recorded in `report_wave4.md`; it is no longer a Wave 3 blocker.

These intervals are per-experiment evidence on one dev sample; they are not
multiple-testing-adjusted claims. The report does not interpret anonymous
channels as physical prices, volumes, or market regimes.

Artifacts: outputs/hft_micro/wave3_v1/experiment_manifest.json,
wave3_fitted_parameters.json, feature_tests.json and runs/hft-micro-wave3-*/.

