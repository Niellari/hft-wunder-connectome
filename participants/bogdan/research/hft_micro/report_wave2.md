# HFT MICRO Preprocessing Wave 2

## Protocol and validation

All runs use the immutable F2 scaling-B protocol: 512 train-role sequences,
1,024 fixed post-warm-up rows each, the same 32 dev sequences, seed 42, the
same 660 F2 features and CatBoost GPU configuration. No selection, protected
holdout, or Stage 0 reserve sequence was read.

S03 matching and S05 graphs were fit from B-train only. S03 found eligible
statistical pairs under the preregistered stability >= 0.70 and absolute
correlation >= 0.30 gates, so both its main and fixed-seed random-matching
control were run. S05 used ridge 0.2, two absolute-partial-correlation
neighbours per node, and fixed-seed node permutations for its control.

Every output includes both CatBoost models, full aligned dev predictions,
fitted preprocessing, feature schema/history, exact independent rescore and
1,000-repeat sequence-cluster bootstrap. All eight predictions have 636,832
rows and align with F2-B on sequence ID, position and targets. The saved
bootstrap's sufficient-moment calculation agrees with the official global
accumulator on the full dev set.

| ID | features added | Global WP | delta vs F2-B | 95% cluster CI |
|---|---:|---:|---:|---:|
| F2-B | 0 | 0.364162 | -- | reference |
| S03 | 16 | 0.364770 | +0.000608 | [-0.002853, +0.003965] |
| S03 random-match control | 16 | 0.365855 | +0.001693 | [-0.002425, +0.006023] |
| S05 | 40 | 0.367137 | +0.002975 | [+0.000396, +0.005664] |
| S05 shuffled-graph control | 40 | 0.367727 | +0.003565 | [+0.000834, +0.006591] |
| E03 | 20 | 0.367387 | +0.003225 | [+0.000436, +0.005949] |
| E04 disagreement | 18 | 0.366503 | +0.002341 | [-0.002132, +0.006447] |
| E04 activity control | 8 | 0.370756 | +0.006594 | [+0.001375, +0.013069] |
| E06 | 66 | 0.365888 | +0.001726 | [-0.010392, +0.013111] |

## Reading the results

- E03 is positive on this dev set, including its sequence-cluster interval.
  This supports testing the observed shock/recovery proxy again; it is not
  evidence of cancellations, replenishment or any physical volume semantics.
- S05 improves over F2-B, but its shuffled-graph control is at least as good.
  The observed result therefore does not isolate useful dependency-graph
  topology from the broader fixed-width graph-feature construction.
- S03 is indistinguishable from both F2-B and its random matching control.
  The accepted assignment is a statistical co-update relation only; these
  results give no support for price-volume level correspondence.
- The simple E04 activity control outperforms the full disagreement variant.
  Thus this wave attributes the positive result to activity components, not
  to their declared joint mismatch or absorption interpretation.
- E06 has a small, non-robust point estimate and a wide interval crossing
  zero. This does not support the specified observed-update excitation
  approximation on this dev sample.

Feature preparation was included in each runner pass, but the completed
runner did not persist a separate preparation field; two-target GPU fit times
were 130--154 s and RSS after each run was recorded. GPU memory snapshots were
55 MiB before and after fit, so they are not a trustworthy peak-VRAM
measurement and are not used for a performance conclusion.

## Artifacts

- outputs/hft_micro/wave2_v1/experiment_manifest.json
- outputs/hft_micro/wave2_v1/wave2_fitted_parameters.json
- outputs/hft_micro/wave2_v1/s03_diagnostics.json
- outputs/hft_micro/wave2_v1/s05_diagnostics.json
- outputs/hft_micro/wave2_v1/runs/hft-micro-wave2-*/

No additional wave, parameter variant, selection evaluation, reserve check, or
model training is started by this report.

