# HFT MICRO Preprocessing Wave 1

## Protocol

Seven CatBoost GPU ablations were run sequentially on the fixed F2 scaling-B
protocol: 512 train-role sequences, 1,024 fixed causal post-warm-up rows per
sequence, the original 32 fixed dev sequences, and seed 42. Each candidate is
F2 plus exactly one approved feature family. No selection, protected holdout,
or Stage 0 reserve sequence was read.

The reference is the saved scaling-B F2 model, not the earlier smaller-matrix
F2 run. Exact GlobalAccumulator rescoring of its saved predictions is
0.364161940. Every candidate prediction file has 636,832 aligned dev rows
and was independently rescored.

| family | added / total features | WP t0 | WP t1 | Global WP | delta to F2-B | 95% seq-cluster bootstrap CI |
|---|---:|---:|---:|---:|---:|---:|
| F2-B | 0 / 660 | 0.391759 | 0.336564 | 0.364162 | 0.000000 | reference |
| S01 | 48 / 708 | 0.400729 | 0.337982 | 0.369355 | +0.005194 | [-0.003139, +0.015733] |
| S02 | 24 / 684 | 0.401225 | 0.339522 | 0.370373 | +0.006211 | [-0.004463, +0.021509] |
| S04 | 32 / 692 | 0.388984 | 0.339640 | 0.364312 | +0.000150 | [-0.004986, +0.005497] |
| S07 | 20 / 680 | 0.383323 | 0.339324 | 0.361324 | -0.002838 | [-0.007869, +0.002082] |
| E01 | 48 / 708 | 0.398814 | 0.337138 | 0.367976 | +0.003814 | [-0.002277, +0.010610] |
| E02 | 60 / 720 | 0.380463 | 0.335223 | 0.357843 | -0.006319 | [-0.017097, +0.001521] |
| E05 | 25 / 685 | 0.392698 | 0.338413 | 0.365555 | +0.001393 | [-0.001835, +0.004516] |

The bootstrap resamples complete independent `seq_ix` clusters 1,000 times.
For each draw it recomputes the two-target global weighted moments equivalent
to `GlobalAccumulator`; it is not an average of sequence-wise correlations.
The full-set moment scores equal the official rescoring to numerical precision.

## What the data supports

- S02 has the largest point estimate (+0.006211) and S01 is second
  (+0.005194). Both primarily raise t0. The present 32-sequence bootstrap is
  compatible with zero improvement, so this ranks candidates for future
  confirmation rather than establishing a reliable gain.
- E01 also has a positive point estimate (+0.003814), again with a confidence
  interval spanning zero. E05 is smaller; direct E05 minus E01 is -0.002301
  (95% CI [-0.008049, +0.002456]). This does not establish that E01 is better.
- E02 is the clearest adverse point estimate (-0.006319), but its interval
  also crosses zero. It should not be promoted from this wave.
- S04 is effectively neutral on this dev set. S07 decreases Global WP even
  though its t1 component rises, because the t0 decline is larger.
- Feature preparation costs 296--638 seconds per family; two-target GPU fits
  cost 121--170 seconds. E05 has the largest preparation cost without a clear
  quality advantage. Historical per-run peak RAM/VRAM was not sampled by the
  completed runner, so this report deliberately does not invent it.

## Validity checks and limitations

All seven outputs contain CatBoost model files, feature schemas, fitted
train-only parameters, histories, metrics, and aligned `seq_ix`,
`step_in_seq`, target, and prediction arrays. The feature tests record finite
outputs, specified width, causal prefix invariance, and F2 preservation. The
functions reset state per sequence; no family asserts price-level or
price-volume physical pairing.

This is one dev split and seven independently trained models. The resulting
point estimates are not a test-set claim, not evidence of a physical order-book
interpretation, and not evidence that CatBoost-specific effects transfer to
another architecture. No next wave or follow-up training is started here.

## Artifact map

- `outputs/hft_micro/wave1_v1/experiment_manifest.json`
- `outputs/hft_micro/wave1_v1/feature_tests.json`
- `outputs/hft_micro/wave1_v1/wave1_fitted_parameters.json`
- `outputs/hft_micro/wave1_v1/comparison.json`
- `outputs/hft_micro/wave1_v1/runs/hft-micro-wave1-*/`

