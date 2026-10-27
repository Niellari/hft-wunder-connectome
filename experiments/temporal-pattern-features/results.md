# HFT MICRO Combined Wave 3 Completion and Wave 4

Fixed protocol: F2 scaling-B, 512 train sequences x 1,024 fixed rows; original
32-sequence dev; seed 42; CatBoost GPU; F2-B Global WP 0.364161940. The eight
models use train-only fitting and causal sequence-local transforms. Every run
has two model files, full aligned dev NPZ predictions, feature schema/fitted
parameters/history in metrics, exact independent GlobalAccumulator rescore and
1,000-repeat sequence-cluster bootstrap. Selection, protected holdout and the
Stage 0 reserve were not read.

| Variant | Global WP | t0 | t1 | Delta F2-B | 95% cluster CI vs F2-B |
|---|---:|---:|---:|---:|---:|
| T06 nonlinear windows | 0.360569 | 0.386401 | 0.334737 | -0.003593 | [-0.014224, +0.007117] |
| T04 signature | 0.364625 | 0.398055 | 0.331195 | +0.000463 | [-0.005510, +0.006184] |
| T04 lead-lag | 0.352121 | 0.384163 | 0.320079 | -0.012041 | [-0.024094, -0.001291] |
| T04 first-order control | 0.356803 | 0.380603 | 0.333003 | -0.007359 | [-0.017164, +0.002828] |
| T07 causal kernels | 0.363875 | 0.392925 | 0.334825 | -0.000287 | [-0.005002, +0.004069] |
| T07 projection control | 0.358942 | 0.381252 | 0.336632 | -0.005220 | [-0.013925, +0.003097] |
| T08 train motifs | 0.355296 | 0.384647 | 0.325946 | -0.008866 | [-0.016559, -0.002035] |
| T08 shuffled motifs | 0.364764 | 0.385578 | 0.343950 | +0.000602 | [-0.003721, +0.005211] |

## Paired controls

The bootstrap recomputes the global metric from resampled `seq_ix` sufficient
moments; it is not an average of per-sequence correlations.

| Difference | Mean delta | 95% cluster CI | P(delta > 0) |
|---|---:|---:|---:|
| T04 signature - first-order control | +0.007989 | [+0.000065, +0.015968] | 0.977 |
| T07 kernels - projection control | +0.005002 | [-0.000426, +0.011084] | 0.967 |
| T08 motifs - shuffled motifs | -0.009468 | [-0.018825, -0.001921] | 0.000 |

## Findings and limits

- T06 has a negative point estimate, but its interval crosses zero; the tested
  nonlinear window statistics do not establish useful signal above F2.
- Ordered depth-2 signatures improve over their lower-order control, but their
  point estimate versus F2-B is inconclusive. This supports a representation
  contrast, not a confirmed gain over the baseline.
- The specified lead-lag embedding is negative. It should not be promoted on
  this evidence.
- Causal kernels are inconclusive against F2-B but are directionally better
  than the random-projection control. The paired interval still crosses zero.
- Train-derived motifs are worse than their temporally shuffled control. The
  tested clustering/medoid construction therefore does not establish value in
  temporal shape; no semantic claim about anonymous columns follows.
- These are unadjusted comparisons on one fixed 32-sequence dev partition.
  Neither positive paired result establishes generalization or physical market
  interpretation.

Validation and paired-control records:
`outputs/hft_micro/wave4_combined_v1/validation_and_controls.json`. Per-run
artifacts live under `outputs/hft_micro/wave4_combined_v1/runs/`.
