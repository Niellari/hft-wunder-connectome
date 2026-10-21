# Alfa Connectome — HFT MICRO research history
## Executive summary
The task is two-target causal forecasting scored by Global Weighted Pearson. The main comparable local protocol is `f2-b-512x1024-dev32-seed42`: seed 42, 512 train-role sequences × 1,024 post-warm-up rows, immutable 32-sequence dev, train-only preprocessing, and sequence-local causal transforms. Its operational reference is F2-B (0.364162). No official validation or protected holdout result is published here.

The highest observed point in the common F2-B protocol is locked Stage C `S02+E04+P1` (0.371388), followed by E04 activity-only (0.370756) and S02 (0.370373). Its paired interval versus S02+E04 crosses zero, so it is not a promoted model. All scores below are independently rescored saved dev predictions when the source closure says so. They are exploratory fixed-dev measurements, not rankable claims across protocol IDs or a generalization result.

## Protocol map and evidence

| Protocol | Purpose / reference | Scope and limitation |
|---|---|---|
| `feature-matrix-dev32-seed42` | Feature Matrix, decomposition and data scaling | Earlier dev32 protocol; compare only inside this block. |
| `f2-b-512x1024-dev32-seed42` | F2-B reference and Waves 1–6 | One reused immutable 32-sequence dev set; no official/holdout confirmation. |

Table columns: **Δ baseline** is the recorded delta to that row's declared baseline. **Control / Δ to it** is only a matched design comparison; it must not be confused with a new baseline.

## Coverage of the original 29 hypotheses

This index is generated from the same run registry as the detailed tables below. A hypothesis may have several implemented variants and a matched control; none is omitted merely because its result was negative.

| Original hypothesis | Completed recorded variants | Where evaluated |
|---|---|---|
| `S01` | `S01` | [detailed rows](experiments/01-feature-engineering/wave1-v1/README.md) |
| `S02` | `S02` | [detailed rows](experiments/01-feature-engineering/wave1-v1/README.md) |
| `S03` | `S03`, `S03_CONTROL` | [detailed rows](experiments/01-feature-engineering/wave2-v1/README.md) |
| `S04` | `S04` | [detailed rows](experiments/01-feature-engineering/wave1-v1/README.md) |
| `S05` | `S05`, `S05_CONTROL` | [detailed rows](experiments/01-feature-engineering/wave2-v1/README.md) |
| `S06` | `S06`, `S06_PCA` | [detailed rows](experiments/03-learned-representations/wave5-v1/README.md) |
| `S07` | `S07` | [detailed rows](experiments/01-feature-engineering/wave1-v1/README.md) |
| `E01` | `E01` | [detailed rows](experiments/01-feature-engineering/wave1-v1/README.md) |
| `E02` | `E02` | [detailed rows](experiments/01-feature-engineering/wave1-v1/README.md) |
| `E03` | `E03` | [detailed rows](experiments/01-feature-engineering/wave2-v1/README.md) |
| `E04` | `E04`, `E04_CONTROL` | [detailed rows](experiments/01-feature-engineering/wave2-v1/README.md) |
| `E05` | `E05` | [detailed rows](experiments/01-feature-engineering/wave1-v1/README.md) |
| `E06` | `E06` | [detailed rows](experiments/01-feature-engineering/wave2-v1/README.md) |
| `T01` | `T01_128`, `T01_2048`, `T01_512`, `T01_NEAR` | [detailed rows](experiments/02-temporal-representations/wave3-v1/README.md) |
| `T02` | `T02_EVENT`, `T02_ROW` | [detailed rows](experiments/02-temporal-representations/wave3-v1/README.md) |
| `T03` | `T03_CUSUM`, `T03_LOCAL` | [detailed rows](experiments/02-temporal-representations/wave3-v1/README.md) |
| `T04` | `T04_CONTROL`, `T04_LEADLAG`, `T04_SIGNATURE` | [detailed rows](experiments/02-temporal-representations/wave4-v1/README.md) |
| `T05` | `T05_HAAR`, `T05_STATS` | [detailed rows](experiments/02-temporal-representations/wave3-v1/README.md) |
| `T06` | `T06`, `T06`, `T06` | [detailed rows](experiments/02-temporal-representations/wave4-v1/README.md) |
| `T07` | `T07_CONTROL`, `T07_KERNELS` | [detailed rows](experiments/02-temporal-representations/wave4-v1/README.md) |
| `T08` | `T08_MOTIFS`, `T08_SHUFFLED` | [detailed rows](experiments/02-temporal-representations/wave4-v1/README.md) |
| `T09` | `T09_RECURRENCE`, `T09_SHUFFLED_STATE` | [detailed rows](experiments/02-temporal-representations/wave3-v1/README.md) |
| `X01` | `X01`, `X01_SCRAMBLED` | [detailed rows](experiments/03-learned-representations/wave5-v1/README.md) |
| `X02` | `X02`, `X02_COMPONENTS` | [detailed rows](experiments/03-learned-representations/wave5-v1/README.md) |
| `X03` | `X03`, `X03_PCA` | [detailed rows](experiments/03-learned-representations/wave5-v1/README.md) |
| `X04` | `X04`, `X04_STATIC` | [detailed rows](experiments/03-learned-representations/wave5-v1/README.md) |
| `L01` | `L01`, `L01_PCA` | [detailed rows](experiments/03-learned-representations/wave5-v1/README.md) |
| `L02` | `L02`, `L02_RANDOM` | [detailed rows](experiments/03-learned-representations/wave5-v1/README.md) |
| `L03` | `L03`, `L03_PCA` | [detailed rows](experiments/03-learned-representations/wave5-v1/README.md) |

## F2 decomposition

VT contributed most of the measured F2 uplift. **Scope:** Local dev only; one decomposition cycle. [Detailed report](experiments/01-feature-engineering/f2-decomposition-v1/README.md).

| ID | What was tested | Global WP | Δ baseline | Control / Δ to it | Conclusion | Evidence status | Source |
|---|---|---:|---:|---|---|---|---|
| `P` | F2 decomposition: P component | 0.294810 | — | — | No paired CI was restored; descriptive fixed-dev comparison only. | verified | [f2-decomposition-v1](experiments/01-feature-engineering/f2-decomposition-v1/README.md) |
| `PD` | F2 decomposition: P+PD component | 0.269786 | — | — | No paired CI was restored; descriptive fixed-dev comparison only. | verified | [f2-decomposition-v1](experiments/01-feature-engineering/f2-decomposition-v1/README.md) |
| `VT` | F2 decomposition: VT component | 0.303173 | — | — | No paired CI was restored; descriptive fixed-dev comparison only. | verified | [f2-decomposition-v1](experiments/01-feature-engineering/f2-decomposition-v1/README.md) |

## F2 scaling

More diverse training sequences improved B over A; denser D-B gain was inconclusive. **Scope:** Nested data budgets and one dev partition. [Detailed report](experiments/01-feature-engineering/f2-scaling-v1/README.md).

| ID | What was tested | Global WP | Δ baseline | Control / Δ to it | Conclusion | Evidence status | Source |
|---|---|---:|---:|---|---|---|---|
| `B` | F2 scaling: 512 sequences × 1,024 rows | 0.364162 | — | — | No paired CI was restored; descriptive fixed-dev comparison only. | verified | [f2-scaling-v1](experiments/01-feature-engineering/f2-scaling-v1/README.md) |
| `C` | F2 scaling: 2,048 × 256 | 0.350313 | — | — | No paired CI was restored; descriptive fixed-dev comparison only. | verified | [f2-scaling-v1](experiments/01-feature-engineering/f2-scaling-v1/README.md) |
| `D` | F2 scaling: 512 × 4,096 | 0.368923 | — | — | No paired CI was restored; descriptive fixed-dev comparison only. | verified | [f2-scaling-v1](experiments/01-feature-engineering/f2-scaling-v1/README.md) |
| `E` | F2 scaling: 2,048 × 1,024 | 0.354625 | — | — | No paired CI was restored; descriptive fixed-dev comparison only. | verified | [f2-scaling-v1](experiments/01-feature-engineering/f2-scaling-v1/README.md) |

## Feature Matrix v2

F2 was the useful causal feature family in this matrix. **Scope:** Small fixed dev protocol; CatBoost and MLP rows are architecture-specific. [Detailed report](experiments/01-feature-engineering/feature-matrix-v2/README.md).

| ID | What was tested | Global WP | Δ baseline | Control / Δ to it | Conclusion | Evidence status | Source |
|---|---|---:|---:|---|---|---|---|
| `F0` | Raw documented channels baseline | 0.268277 | — | — | No paired CI was restored; descriptive fixed-dev comparison only. | verified | [feature-matrix-v2](experiments/01-feature-engineering/feature-matrix-v2/README.md) |
| `F1` | First causal feature family | 0.261509 | — | — | No paired CI was restored; descriptive fixed-dev comparison only. | verified | [feature-matrix-v2](experiments/01-feature-engineering/feature-matrix-v2/README.md) |
| `F2` | Selected causal F2 feature family | 0.312812 | — | — | No paired CI was restored; descriptive fixed-dev comparison only. | verified | [feature-matrix-v2](experiments/01-feature-engineering/feature-matrix-v2/README.md) |
| `F3` | Alternative causal feature family | 0.267270 | — | — | No paired CI was restored; descriptive fixed-dev comparison only. | verified | [feature-matrix-v2](experiments/01-feature-engineering/feature-matrix-v2/README.md) |
| `F4` | Alternative causal feature family | 0.271234 | — | — | No paired CI was restored; descriptive fixed-dev comparison only. | verified | [feature-matrix-v2](experiments/01-feature-engineering/feature-matrix-v2/README.md) |
| `F0` | Raw documented channels baseline | 0.263251 | — | — | No paired CI was restored; descriptive fixed-dev comparison only. | verified | [feature-matrix-v2](experiments/01-feature-engineering/feature-matrix-v2/README.md) |
| `RESUME1` | hft-micro-feature-matrix-v2-mlp-f1-resume1 | 0.261360 | — | — | No paired CI was restored; descriptive fixed-dev comparison only. | verified | [feature-matrix-v2](experiments/01-feature-engineering/feature-matrix-v2/README.md) |
| `F2` | Selected causal F2 feature family | 0.280029 | — | — | No paired CI was restored; descriptive fixed-dev comparison only. | verified | [feature-matrix-v2](experiments/01-feature-engineering/feature-matrix-v2/README.md) |
| `F3` | Alternative causal feature family | 0.268228 | — | — | No paired CI was restored; descriptive fixed-dev comparison only. | verified | [feature-matrix-v2](experiments/01-feature-engineering/feature-matrix-v2/README.md) |
| `F4` | Alternative causal feature family | 0.251681 | — | — | No paired CI was restored; descriptive fixed-dev comparison only. | verified | [feature-matrix-v2](experiments/01-feature-engineering/feature-matrix-v2/README.md) |

## Wave 1 event features

Point gains were bootstrap-inconclusive. **Scope:** Exploratory fixed dev comparisons. [Detailed report](experiments/01-feature-engineering/wave1-v1/README.md).

| ID | What was tested | Global WP | Δ baseline | Control / Δ to it | Conclusion | Evidence status | Source |
|---|---|---:|---:|---|---|---|---|
| `E01` | Causal positive/negative change-flow aggregates | 0.367976 | +0.003814 | — | No paired CI was restored; descriptive fixed-dev comparison only. | verified | [wave1-v1](experiments/01-feature-engineering/wave1-v1/README.md) |
| `E02` | Age, run-length and update-burstiness statistics | 0.357843 | -0.006319 | — | No paired CI was restored; descriptive fixed-dev comparison only. | verified | [wave1-v1](experiments/01-feature-engineering/wave1-v1/README.md) |
| `E05` | Train-scaled surprise and coincident extremes | 0.365555 | +0.001393 | — | No paired CI was restored; descriptive fixed-dev comparison only. | verified | [wave1-v1](experiments/01-feature-engineering/wave1-v1/README.md) |
| `S01` | Order-statistic distribution profiles across documented groups | 0.369355 | +0.005194 | — | No paired CI was restored; descriptive fixed-dev comparison only. | verified | [wave1-v1](experiments/01-feature-engineering/wave1-v1/README.md) |
| `S02` | Concentration, top-k share and rank-gap features | 0.370373 | +0.006211 | — | No paired CI was restored; descriptive fixed-dev comparison only. | verified | [wave1-v1](experiments/01-feature-engineering/wave1-v1/README.md) |
| `S04` | Train-only latent factor projections and residuals | 0.364312 | +0.000150 | — | No paired CI was restored; descriptive fixed-dev comparison only. | verified | [wave1-v1](experiments/01-feature-engineering/wave1-v1/README.md) |
| `S07` | Side-specific quantile/tail asymmetry profiles | 0.361324 | -0.002838 | — | No paired CI was restored; descriptive fixed-dev comparison only. | verified | [wave1-v1](experiments/01-feature-engineering/wave1-v1/README.md) |

## Wave 2 structural/event controls

Controls prevent a causal feature claim. **Scope:** Fixed dev; multiple hypotheses. [Detailed report](experiments/01-feature-engineering/wave2-v1/README.md).

| ID | What was tested | Global WP | Δ baseline | Control / Δ to it | Conclusion | Evidence status | Source |
|---|---|---:|---:|---|---|---|---|
| `E03` | Causal shock depletion/recovery proxy | 0.367387 | +0.003140 | — | Positive local CI; still exploratory without multiplicity/holdout confirmation. | verified | [wave2-v1](experiments/01-feature-engineering/wave2-v1/README.md) |
| `E04` | Activity/shape disagreement proxy | 0.366503 | +0.002279 | `E04_CONTROL` (-0.004253) | Point comparison is inconclusive: local CI crosses zero. | verified | [wave2-v1](experiments/01-feature-engineering/wave2-v1/README.md) |
| `E04_CONTROL` | Activity-only control | 0.370756 | +0.006511 | — | Positive local CI; still exploratory without multiplicity/holdout confirmation. | verified | [wave2-v1](experiments/01-feature-engineering/wave2-v1/README.md) |
| `E06` | Observed-update excitation states | 0.365888 | +0.001435 | — | Point comparison is inconclusive: local CI crosses zero. | verified | [wave2-v1](experiments/01-feature-engineering/wave2-v1/README.md) |
| `S03` | Train-only stable co-update matching | 0.364770 | +0.000597 | `S03_CONTROL` (-0.001085) | Point comparison is inconclusive: local CI crosses zero. | verified | [wave2-v1](experiments/01-feature-engineering/wave2-v1/README.md) |
| `S03_CONTROL` | Random-matching control | 0.365855 | +0.001629 | — | Point comparison is inconclusive: local CI crosses zero. | verified | [wave2-v1](experiments/01-feature-engineering/wave2-v1/README.md) |
| `S05` | Partial-correlation graph features | 0.367137 | +0.002961 | `S05_CONTROL` (-0.000590) | Positive local CI; still exploratory without multiplicity/holdout confirmation. | verified | [wave2-v1](experiments/01-feature-engineering/wave2-v1/README.md) |
| `S05_CONTROL` | Shuffled-graph control | 0.367727 | +0.003625 | — | Positive local CI; still exploratory without multiplicity/holdout confirmation. | verified | [wave2-v1](experiments/01-feature-engineering/wave2-v1/README.md) |

## Wave 3 temporal representations

Far-history proposals were not established. **Scope:** No confirmed improvement over F2-B. [Detailed report](experiments/02-temporal-representations/wave3-v1/README.md).

| ID | What was tested | Global WP | Δ baseline | Control / Δ to it | Conclusion | Evidence status | Source |
|---|---|---:|---:|---|---|---|---|
| `T01_128` | 128-row causal history summaries | 0.365120 | +0.000891 | — | Point comparison is inconclusive: local CI crosses zero. | verified | [wave3-v1](experiments/02-temporal-representations/wave3-v1/README.md) |
| `T01_2048` | 2,048-row causal history summaries | 0.357461 | -0.006540 | — | Point comparison is inconclusive: local CI crosses zero. | verified | [wave3-v1](experiments/02-temporal-representations/wave3-v1/README.md) |
| `T01_512` | 512-row causal history summaries | 0.356990 | -0.007373 | — | Point comparison is inconclusive: local CI crosses zero. | verified | [wave3-v1](experiments/02-temporal-representations/wave3-v1/README.md) |
| `T01_NEAR` | Near-history control | 0.357121 | -0.007059 | — | Negative local CI versus baseline; do not promote. | verified | [wave3-v1](experiments/02-temporal-representations/wave3-v1/README.md) |
| `T02_EVENT` | Event-indexed causal history | 0.352160 | -0.012157 | `T02_ROW` (-0.014472) | Negative local CI versus baseline; do not promote. | verified | [wave3-v1](experiments/02-temporal-representations/wave3-v1/README.md) |
| `T02_ROW` | Row-history control | 0.366632 | +0.002508 | — | Positive local CI; still exploratory without multiplicity/holdout confirmation. | verified | [wave3-v1](experiments/02-temporal-representations/wave3-v1/README.md) |
| `T03_CUSUM` | CUSUM change-point state | 0.355220 | -0.009034 | `T03_LOCAL` (-0.010534) | Negative local CI versus baseline; do not promote. | verified | [wave3-v1](experiments/02-temporal-representations/wave3-v1/README.md) |
| `T03_LOCAL` | Local-innovation control | 0.365754 | +0.001437 | — | Point comparison is inconclusive: local CI crosses zero. | verified | [wave3-v1](experiments/02-temporal-representations/wave3-v1/README.md) |
| `T05_HAAR` | Causal Haar contrasts and energies | 0.366903 | +0.002611 | `T05_STATS` (+0.002753) | Point comparison is inconclusive: local CI crosses zero. | verified | [wave3-v1](experiments/02-temporal-representations/wave3-v1/README.md) |
| `T05_STATS` | Rolling-statistics control | 0.364150 | -0.000049 | — | Point comparison is inconclusive: local CI crosses zero. | verified | [wave3-v1](experiments/02-temporal-representations/wave3-v1/README.md) |
| `T09_RECURRENCE` | Ordinal/recurrence representation | 0.365520 | +0.001274 | `T09_SHUFFLED_STATE` (-0.003824) | Point comparison is inconclusive: local CI crosses zero. | verified | [wave3-v1](experiments/02-temporal-representations/wave3-v1/README.md) |
| `T09_SHUFFLED_STATE` | Shuffled-state control | 0.369344 | +0.005001 | — | Point comparison is inconclusive: local CI crosses zero. | verified | [wave3-v1](experiments/02-temporal-representations/wave3-v1/README.md) |

## Wave 4 temporal controls

No temporal representation was confirmed above F2-B. **Scope:** Paired controls and unadjusted local dev comparisons. [Detailed report](experiments/02-temporal-representations/wave4-v1/README.md).

| ID | What was tested | Global WP | Δ baseline | Control / Δ to it | Conclusion | Evidence status | Source |
|---|---|---:|---:|---|---|---|---|
| `T04_CONTROL` | First-order control | 0.356803 | -0.007610 | — | Point comparison is inconclusive: local CI crosses zero. | verified | [wave4-v1](experiments/02-temporal-representations/wave4-v1/README.md) |
| `T04_LEADLAG` | Lead-lag ordered cross terms | 0.352121 | -0.011847 | — | Negative local CI versus baseline; do not promote. | verified | [wave4-v1](experiments/02-temporal-representations/wave4-v1/README.md) |
| `T04_SIGNATURE` | Depth-2 ordered signatures | 0.364625 | +0.000379 | `T04_CONTROL` (+0.007821) | Point comparison is inconclusive: local CI crosses zero. | verified | [wave4-v1](experiments/02-temporal-representations/wave4-v1/README.md) |
| `T06` | Bounded nonlinear causal window statistics | 0.360569 | -0.003802 | — | Point comparison is inconclusive: local CI crosses zero. | verified | [wave4-v1](experiments/02-temporal-representations/wave4-v1/README.md) |
| `T07_CONTROL` | Projection control | 0.358942 | -0.005386 | — | Point comparison is inconclusive: local CI crosses zero. | verified | [wave4-v1](experiments/02-temporal-representations/wave4-v1/README.md) |
| `T07_KERNELS` | Fixed causal dilated kernel pooling | 0.363875 | -0.000403 | `T07_CONTROL` (+0.004933) | Point comparison is inconclusive: local CI crosses zero. | verified | [wave4-v1](experiments/02-temporal-representations/wave4-v1/README.md) |
| `T08_MOTIFS` | Train-derived temporal motifs | 0.355296 | -0.008750 | `T08_SHUFFLED` (-0.009468) | Negative local CI versus baseline; do not promote. | verified | [wave4-v1](experiments/02-temporal-representations/wave4-v1/README.md) |
| `T08_SHUFFLED` | Shuffled-motif control | 0.364764 | +0.000548 | — | Point comparison is inconclusive: local CI crosses zero. | verified | [wave4-v1](experiments/02-temporal-representations/wave4-v1/README.md) |

Historical invalid/superseded attempts are retained for provenance and excluded from canonical comparisons.

| ID | What was tested | Global WP | Δ baseline | Control / Δ to it | Conclusion | Evidence status | Source |
|---|---|---:|---:|---|---|---|---|
| `T06` | Bounded nonlinear causal window statistics | 0.359533 | -0.004852 | — | Point comparison is inconclusive: local CI crosses zero. | historical; excluded | [wave4-v1](experiments/02-temporal-representations/wave4-v1/README.md) |
| `T06` | Bounded nonlinear causal window statistics | 0.353238 | -0.010923 | — | Negative local CI versus baseline; do not promote. | historical; excluded | [wave4-v1](experiments/02-temporal-representations/wave4-v1/README.md) |

## Wave 5 learned and deterministic representations

Sixteen completed configurations have independently rescored predictions; no representation advantage survived the reported family-wise caution. **Scope:** One reused dev split and post-selection; target-wise WP was not restored in the compact closure ledger. [Detailed report](experiments/03-learned-representations/wave5-v1/README.md).

| ID | What was tested | Global WP | Δ baseline | Control / Δ to it | Conclusion | Evidence status | Source |
|---|---|---:|---:|---|---|---|---|
| `X01` | Multi-lag cross-group change interactions | 0.363526 | -0.000636 | `X01_SCRAMBLED` (+0.000372) | Matched scrambling contrast is inconclusive. | verified; target-wise WP not restored in compact closure | [wave5-v1](experiments/03-learned-representations/wave5-v1/README.md) |
| `X01_SCRAMBLED` | Scrambled lag-order control for X01 | 0.363154 | -0.001008 | — | Control member; no standalone causal claim. | verified; target-wise WP not restored in compact closure | [wave5-v1](experiments/03-learned-representations/wave5-v1/README.md) |
| `X02` | Compact nonlinear activity/surprise interactions | 0.365987 | +0.001825 | `X02_COMPONENTS` (-0.002576) | Component control is better; no interaction-specific evidence. | verified; target-wise WP not restored in compact closure | [wave5-v1](experiments/03-learned-representations/wave5-v1/README.md) |
| `X02_COMPONENTS` | Additive-components control for X02 | 0.368563 | +0.004401 | — | Control has the higher point estimate; still exploratory. | verified; target-wise WP not restored in compact closure | [wave5-v1](experiments/03-learned-representations/wave5-v1/README.md) |
| `X03` | Soft clustered geometry of train-only F2 PCA space | 0.358290 | -0.005872 | `X03_PCA` (-0.010811) | Worse than PCA control; original invalid retry is excluded. | verified corrected retry; target-wise WP not restored in compact closure | [wave5-v1](experiments/03-learned-representations/wave5-v1/README.md) |
| `X03_PCA` | Train-only PCA representation control for X03 | 0.369101 | +0.004939 | — | Highest Wave 5 point estimate, but selection-biased and not family-wise robust. | verified; target-wise WP not restored in compact closure | [wave5-v1](experiments/03-learned-representations/wave5-v1/README.md) |
| `X04` | Dynamic normalized group profiles at 64/256 causal windows | 0.359767 | -0.004395 | `X04_STATIC` (+0.007218) | Directional dynamic-over-static difference is not bootstrap-robust. | verified; target-wise WP not restored in compact closure | [wave5-v1](experiments/03-learned-representations/wave5-v1/README.md) |
| `X04_STATIC` | Static normalization control for X04 | 0.352549 | -0.011613 | — | Control member; no standalone causal claim. | verified; target-wise WP not restored in compact closure | [wave5-v1](experiments/03-learned-representations/wave5-v1/README.md) |
| `L03` | Random projection representation of standardized F2 | 0.364452 | +0.000290 | `L03_PCA` (-0.004537) | PCA control is nominally better; not family-wise robust. | verified; target-wise WP not restored in compact closure | [wave5-v1](experiments/03-learned-representations/wave5-v1/README.md) |
| `L03_PCA` | Train-only PCA control for L03 | 0.368989 | +0.004827 | — | Nominally PCA-favouring; not family-wise robust. | verified; target-wise WP not restored in compact closure | [wave5-v1](experiments/03-learned-representations/wave5-v1/README.md) |
| `S06` | Train-only masked DeepSets encoder representation | 0.365067 | +0.000905 | `S06_PCA` (-0.001706) | Does not beat matched PCA control. | verified; target-wise WP not restored in compact closure | [wave5-v1](experiments/03-learned-representations/wave5-v1/README.md) |
| `S06_PCA` | Train-only PCA control for DeepSets representation | 0.366772 | +0.002610 | — | Control point estimate; no learned advantage demonstrated. | verified; target-wise WP not restored in compact closure | [wave5-v1](experiments/03-learned-representations/wave5-v1/README.md) |
| `L01` | Causal next-feature Conv-64 encoder | 0.365471 | +0.001309 | `L01_PCA` (-0.000765) | Valid retry, but no incremental benefit over temporal PCA. | verified retry; target-wise WP not restored in compact closure | [wave5-v1](experiments/03-learned-representations/wave5-v1/README.md) |
| `L01_PCA` | Temporal PCA control for L01 | 0.366236 | +0.002074 | — | Control point estimate; learned causal objective not supported. | verified; target-wise WP not restored in compact closure | [wave5-v1](experiments/03-learned-representations/wave5-v1/README.md) |
| `L02` | Causal contrastive Conv-128 encoder | 0.361195 | -0.002967 | `L02_RANDOM` (+0.001854) | Weak directional edge over random, but below F2-B and inconclusive. | verified; target-wise WP not restored in compact closure | [wave5-v1](experiments/03-learned-representations/wave5-v1/README.md) |
| `L02_RANDOM` | Frozen-random control for L02 | 0.359342 | -0.004820 | — | Control member; no standalone causal claim. | verified; target-wise WP not restored in compact closure | [wave5-v1](experiments/03-learned-representations/wave5-v1/README.md) |

## Wave 6 landscape dynamics

G1 is nominally positive against its control and P1 is a secondary point candidate; both remain exploratory. **Scope:** Eight hypothesis tests on the same reused dev; no reserve access. [Detailed report](experiments/04-modeling/wave6-v1/README.md).

| ID | What was tested | Global WP | Δ baseline | Control / Δ to it | Conclusion | Evidence status | Source |
|---|---|---:|---:|---|---|---|---|
| `G1` | Causal groupwise quantile-profile shape changes | 0.368575 | +0.004413 | `G1_CONTROL` (+0.006259) | Nominally positive versus matched control; exploratory only. | independently rescored; paired CI recorded | [wave6-v1](experiments/04-modeling/wave6-v1/README.md) |
| `G2` | Causal profile displacement/deformation distance | 0.357918 | -0.006244 | `G2_CONTROL` (-0.005831) | Directionally worse than matched control. | independently rescored; paired CI recorded | [wave6-v1](experiments/04-modeling/wave6-v1/README.md) |
| `K1` | Local regression slope, R² and residual scale | 0.358722 | -0.005440 | `K1_CONTROL` (-0.009731) | Directionally worse than matched control. | independently rescored; paired CI recorded | [wave6-v1](experiments/04-modeling/wave6-v1/README.md) |
| `K2` | Slope acceleration and cross-scale agreement | 0.365781 | +0.001619 | `K2_CONTROL` (+0.000574) | Matched comparison is inconclusive. | independently rescored; paired CI recorded | [wave6-v1](experiments/04-modeling/wave6-v1/README.md) |
| `C1` | Collective directional organization | 0.366637 | +0.002475 | `C1_CONTROL` (+0.001481) | Matched comparison is inconclusive. | independently rescored; paired CI recorded | [wave6-v1](experiments/04-modeling/wave6-v1/README.md) |
| `C2` | Rolling correlation reconfiguration | 0.364379 | +0.000217 | `C2_CONTROL` (-0.002600) | Directionally worse than matched control. | independently rescored; paired CI recorded | [wave6-v1](experiments/04-modeling/wave6-v1/README.md) |
| `P1` | Displacement-to-path directional efficiency | 0.368923 | +0.004762 | `P1_CONTROL` (+0.007015) | Favourable point estimate, but matched CI crosses zero. | independently rescored; paired CI recorded | [wave6-v1](experiments/04-modeling/wave6-v1/README.md) |
| `P2` | Causal trend-phase age and stability change | 0.364894 | +0.000732 | `P2_CONTROL` (-0.000276) | Matched comparison is inconclusive. | independently rescored; paired CI recorded | [wave6-v1](experiments/04-modeling/wave6-v1/README.md) |

## Wave 6 Stage C locked combinations

Pre-locked combinations did not establish incremental G1 or P1 value beyond S02+E04 activity. **Scope:** One fixed dev split; all reserve/holdout access remained prohibited. [Detailed report](experiments/04-modeling/wave6-v1/README.md).

| ID | What was tested | Global WP | Δ baseline | Control / Δ to it | Conclusion | Evidence status | Source |
|---|---|---:|---:|---|---|---|---|
| `STAGEC_G1_P1` | Locked G1+P1 combination over F2-B | 0.363966 | -0.000196 | — | No evidence of gain over F2-B. | independently rescored Stage C | [wave6-stagec-v1](experiments/04-modeling/wave6-v1/README.md) |
| `STAGEC_S02_E04` | Locked older S02+E04 activity combination | 0.370092 | +0.005930 | — | Positive point estimate; paired interval crosses zero. | independently rescored Stage C | [wave6-stagec-v1](experiments/04-modeling/wave6-v1/README.md) |
| `STAGEC_S02_E04_G1` | Incremental G1 over locked S02+E04 | 0.367545 | -0.002569 | — | Directionally detrimental; Holm-adjusted result not significant. | independently rescored Stage C | [wave6-stagec-v1](experiments/04-modeling/wave6-v1/README.md) |
| `STAGEC_S02_E04_P1` | Incremental P1 over locked S02+E04 | 0.371388 | +0.001303 | — | Favourable point estimate, but paired interval crosses zero. | independently rescored Stage C | [wave6-stagec-v1](experiments/04-modeling/wave6-v1/README.md) |
| `STAGEC_S02_E04_G1_P1` | Incremental G1+P1 over locked S02+E04 | 0.369750 | -0.000434 | — | No evidence of complementary value. | independently rescored Stage C | [wave6-stagec-v1](experiments/04-modeling/wave6-v1/README.md) |
