# H13 — overlap sensitivity of R/V states

Status: **complete**. H13 compares the per-instrument `k=2` R/V partition obtained from 5,000 non-overlapping windows with a model fit to 5,000 densely overlapping windows sampled from the same 100 row groups.

## Data and execution

- Source: `train.parquet`, SHA-256 `4a7756449a4bcf272cf715bb405a2152987041605f6c1cce650243ab2abf4e81`; 10,607 row groups, 20,000 rows each. The runner reads only `i0_dv0..3` and `i1_dv0..3`; targets, `VALID`, and `is_scored` are not read.
- Five corrected whole-row-group folds use `int64(row_group_index) % 5`; heldout sizes are 424,400, 424,400, 424,200, 424,200, and 424,200 non-overlap windows. H8 fold-specific train-only RMS scales form V. Within a fold, R/V means and standard deviations are fit on the non-overlap 5,000-object training reference and applied unchanged to both arms.
- Both arms use the same deterministic 100 training row groups per fold, same `k`-medoids seed, three restarts, and 30-iteration cap. The non-overlap arm samples 50 distinct windows from the 200 stride-100 windows per group. The overlap arm samples **one random run of 50 consecutive step-1 endpoints per same group**. It is not the exhaustive rolling-window pool. A 50-window run spans 149 source rows; the non-overlap sample covers up to 5,000 distinct source rows per group.
- Primary heldout comparison uses every non-overlap window from heldout groups. Silhouette uses the same deterministic 1,000 non-overlap objects for both fitted models. Rolling sensitivity uses the same 100 heldout groups and 10 consecutive endpoints per group for both models; the primary-test label mapping is reused for aligned disagreement there.
- A/B uses contiguous halves A=0–5302 and B=5303–10606. Row-group order is an index, not chronology.
- Full run: 73.4 seconds. The fit sample IDs, overlap endpoints, rolling evaluation endpoints, fold counts, and 28 inference transforms/medoid sets are saved in the ignored H13 output directory. The H12 non-overlap fit IDs were reproduced exactly for the corrected folds and seeds.

## Five-fold heldout results

Silhouette ranges are across the five whole-group folds; nearest-medoid distances are means across folds under the shared standardized R/V geometry. Cluster-0 ranges are descriptive because cluster IDs are arbitrary in each fit.

| Coin | Evaluation | Training arm | Silhouette mean (range) | Mean nearest-medoid distance | Cluster-0 share range |
|---|---|---|---:|---:|---:|
| i0 | Non-overlap test | Non-overlap | 0.599 (0.586–0.619) | 0.618 | 0.357–0.590 |
| i0 | Non-overlap test | Overlap | 0.604 (0.552–0.631) | 0.630 | 0.338–0.709 |
| i1 | Non-overlap test | Non-overlap | 0.664 (0.645–0.680) | 0.558 | 0.375–0.607 |
| i1 | Non-overlap test | Overlap | 0.669 (0.660–0.678) | 0.574 | 0.323–0.651 |
| i0 | Rolling sample | Non-overlap | 0.598 (0.570–0.638) | 0.638 | 0.359–0.574 |
| i0 | Rolling sample | Overlap | 0.602 (0.508–0.682) | 0.638 | 0.326–0.689 |
| i1 | Rolling sample | Non-overlap | 0.627 (0.595–0.685) | 0.613 | 0.294–0.583 |
| i1 | Rolling sample | Overlap | 0.631 (0.585–0.691) | 0.626 | 0.273–0.647 |

The overlap-trained model has a slightly higher mean heldout silhouette in both instruments, but the difference varies by fold: overlap-minus-non-overlap is `+0.012, +0.006, +0.036, +0.024, −0.054` for i0 on the primary test and `+0.014, +0.006, +0.009, +0.002, −0.008` for i1. Rolling-sample differences are also mixed. Its mean nearest-medoid distance is slightly larger on the primary test for both coins. These modest geometry differences do not establish predictive gain or a better physical state representation.

### Partition agreement between arms

Labels were matched by a two-label assignment on the primary heldout non-overlap set. The same mapping was reused for the rolling sample.

| Coin | Evaluation | Mean ARI (range) | Mean NMI | Aligned disagreement |
|---|---|---:|---:|---:|
| i0 | Non-overlap test | 0.756 (0.666–0.926) | 0.711 | 6.6% |
| i1 | Non-overlap test | 0.869 (0.768–0.968) | 0.819 | 3.4% |
| i0 | Rolling sample | 0.775 (0.624–0.921) | 0.731 | 6.0% |
| i1 | Rolling sample | 0.841 (0.578–0.937) | 0.796 | 4.3% |

The two training schemes usually preserve most assignments, especially for i1, while leaving a measurable, fold-dependent difference. The rolling sample is highly dependent because each 10-window run shares 99 of 100 rows between adjacent objects; it is descriptive, not an independent validation sample.

## A→B transfer

| Coin | Comparison on the same B non-overlap windows | ARI | NMI | Aligned disagreement |
|---|---|---:|---:|---:|
| i0 | A non-overlap vs B-local non-overlap fit | 0.880 | 0.829 | — |
| i0 | A overlap vs B-local overlap fit | 0.800 | 0.747 | — |
| i0 | A overlap vs A non-overlap | 0.876 | 0.822 | 3.2% |
| i1 | A non-overlap vs B-local non-overlap fit | 0.984 | 0.966 | — |
| i1 | A overlap vs B-local overlap fit | 0.762 | 0.711 | — |
| i1 | A overlap vs A non-overlap | 0.798 | 0.743 | 5.3% |

The B-local model is an in-sample reference on B groups, not independent temporal validation. For the non-overlap arm, its exact fit windows are among the evaluated B objects. For the overlap arm, B training windows are different objects but come from the same B row groups and share rows with the evaluated non-overlap windows. Thus the A/B agreement is descriptive partition consistency and includes same-group dependence.

The direct A-overlap versus A-non-overlap comparison is cleaner for the sampling-design question: both A models are applied to the same B non-overlap objects using their own saved A transform. It shows high but imperfect agreement, with lower consistency for i1 than i0.

## Medoids and geometry

Distance is Euclidean on standardized `(R,V)`. The fold-0 i0 medoids differ between the sampling arms: non-overlap training gives raw R/V medoids approximately `[(0.354, 1.432), (0.040, 0.156)]`; overlap training gives `[(0.071, 0.271), (0.404, 1.652)]`. Cluster IDs are arbitrary; coordinates are shown unordered. The notebook plots the same rolling heldout points against each arm’s nearest-medoid regions, with labels aligned on the primary heldout set.

In fold 0 i0, the full-test and rolling-test median distance for the overlap model happen to be exactly 0.495899. This is not reuse of the test objects: the full test has 424,400 windows and 282,359 unique distances, while the rolling sample has different windows and 397 unique distances. Both medians fall on a tied distance value in the discrete R/V geometry (94,502 primary points and 146 rolling points equal that value); their mean distances differ (0.577 vs 0.528).

## Verdict and limits

The data do **not** support a decisive preference for one sampling scheme. Overlap training gives slightly higher mean silhouette, while its primary heldout medoid distances are slightly larger; ARI/NMI show mostly similar but not identical partitions, with instrument- and fold-specific differences. The 5,000-object budget hides a major difference in effective row coverage: 5,000 distinct non-overlap rows per group versus 149 rows in the sampled overlapping run. H13 therefore measures the effect of this particular training sampling design, not the best possible use of all rolling windows.

Clusters have no external market-regime labels, so neither cluster can be called “volatile”, “quiet”, or “large-player activity”. No target prediction, PnL, IID confidence intervals, or bootstrap stability analysis was performed. A/B row-group order is not chronology. H13 uses the corrected fold formula and train-only scales; prior H12 A→B and rolling outputs are separate from the earlier flawed CV fold run.

## Artifacts

- Plan: `superpowers/plans/2026-11-05-H13-overlap-rv-sensitivity.md`
- Config: `notebooks/configs/h13_overlap_rv_sensitivity.yaml`
- Runner: `scripts/research/h13_overlap_rv_sensitivity.py`
- Notebook: `notebooks/experiments/H13_overlap_rv_sensitivity.ipynb`
- Derived outputs: ignored `data/outputs/H13_overlap_rv_sensitivity/`
- Exact W1 config and runner: `notebooks/configs/h13_overlap_w1_exact.yaml`, `scripts/research/h13_overlap_w1_exact.py`
- R/V plot overlays with W1 classes: `scripts/research/h13_w1_rv_overlay.py`

## Exact marginal W1 extension

The W1 extension is stored separately under the ignored data/outputs/H13_overlap_rv_sensitivity/w1_exact/ directory. It reuses the H13 sample manifest exactly (SHA-256 4276d0250f31730510dcb6a47e4b7cf4d63f405f8710f6c38457b3d908c98313), including all training windows/endpoints, primary and rolling evaluation IDs, folds, and seeds. The corrected fold rule is int64(row_group_index) % 5; A/B uses the matching H13 boundary A=0–5302 and B=5303–10606. The full run took 188.9 seconds.

The source fields are stored as Arrow float32; exactness here means exact empirical W1 relative to these stored samples. For one instrument and one 100-row window, each of its four dv channels is sorted separately. Per-channel distance is the mean absolute difference between its sorted values, divided by that channel's frozen training-only RMS increment scale. The metric averages these four channel distances. There is no coordinate centering or standardization. This is an average of four marginal W1 distances, not a joint four-dimensional distribution metric; cross-channel dependence is not encoded. CV scales are calculated from training row groups only and shared across both sampling arms. A/B scales are recomputed separately within A and B.

### CV results

Silhouette values below are measured in exact W1 geometry on the same 1,000 primary non-overlap sample objects for the two arms within each fold. The numbers should not be compared directly with R/V silhouettes because the distance geometries differ.

| Instrument | Test sample | Training arm | Mean silhouette (fold range) | Mean nearest-medoid distance | Cluster-0 share range |
|---|---|---|---:|---:|---:|
| i0 | Non-overlap | Non-overlap | 0.531 (0.517–0.565) | 0.144 | 0.366–0.699 |
| i0 | Non-overlap | Overlap | 0.552 (0.527–0.576) | 0.146 | 0.315–0.658 |
| i1 | Non-overlap | Non-overlap | 0.572 (0.541–0.591) | 0.184 | 0.394–0.608 |
| i1 | Non-overlap | Overlap | 0.589 (0.558–0.610) | 0.191 | 0.308–0.625 |
| i0 | Rolling 100×10 | Non-overlap | 0.526 (0.470–0.569) | 0.145 | 0.373–0.670 |
| i0 | Rolling 100×10 | Overlap | 0.552 (0.514–0.594) | 0.144 | 0.328–0.635 |
| i1 | Rolling 100×10 | Non-overlap | 0.547 (0.504–0.637) | 0.194 | 0.316–0.603 |
| i1 | Rolling 100×10 | Overlap | 0.565 (0.513–0.658) | 0.199 | 0.272–0.632 |

The overlap-trained models have slightly higher mean silhouette in this W1 geometry, but both the fold ranges and nearest-medoid distances show that this is not a uniform gain. Cross-arm labels remain mostly similar on the full non-overlap test: i0 mean ARI 0.808 and aligned disagreement 5.1%; i1 mean ARI 0.864 and disagreement 3.6%. On the rolling samples, mean ARI is 0.805 for i0 and 0.844 for i1; disagreement reusing the primary label map is 5.3% and 4.3%. Adjacent rolling windows share 99 of 100 rows, so these are dependent descriptive samples.

### Medoid geometry

Medoid separation is evaluated using the same split-specific channel scales for both arms. Within-arm separation is the exact W1 distance between the two medoids; cross-arm displacement matches the two medoids by the minimum-cost permutation and reports total and mean matched distance.

| Instrument | Mean within-arm separation, non-overlap fit | Mean within-arm separation, overlap fit | Mean cross-arm matched displacement, folds (range) |
|---|---:|---:|---:|
| i0 | 0.416 | 0.440 | 0.0568 (0.0208–0.0867) |
| i1 | 0.557 | 0.629 | 0.0729 (0.0391–0.1314) |

The matched medoid displacements are smaller than the typical distance between a model's two medoids. They still vary by fold, and cluster shares can shift materially between arms. Fold-0 sorted medoid quantile curves are shown in the notebook; paired curves use the minimum W1 assignment. This visualizes distribution-level differences without attributing physical meaning to either cluster.

### A/B transfer

| Instrument | Comparison on the same B non-overlap windows | ARI | NMI | Aligned disagreement |
|---|---|---:|---:|---:|
| i0 | A non-overlap vs B-local non-overlap fit | 0.702 | 0.663 | 8.1% |
| i0 | A overlap vs B-local overlap fit | 0.889 | 0.837 | 2.9% |
| i0 | A overlap vs A non-overlap | 0.902 | 0.851 | 2.5% |
| i1 | A non-overlap vs B-local non-overlap fit | 0.917 | 0.870 | 2.1% |
| i1 | A overlap vs B-local overlap fit | 0.753 | 0.703 | 6.6% |
| i1 | A overlap vs A non-overlap | 0.754 | 0.704 | 6.6% |

The B-local comparison is in-sample reference agreement, not independent heldout validation or target prediction: it evaluates B-fitted partitions on the same B windows, including exact non-overlap fit objects and overlap training windows from the same groups/source rows. A/B row-group indices are not chronology. Medoid distances are compared only within a shared scale: CV arms use the same fold scales, and the A overlap/non-overlap medoid comparison uses A scales. No cross-half medoid displacement is reported.

### R/V projections with W1 labels

The notebook adds fold-0 R/V coordinate plots for the same rolling windows. Point color is the R/V class; marker shape is the exact W1 class from the matching non-overlap or overlap training arm. R/V labels and W1 labels are each aligned across their two arms using their own primary non-overlap test comparison. This makes cross-representation agreement visible per point; class IDs remain arbitrary and do not identify physical regimes. See the generated figures `data/outputs/H13_overlap_rv_sensitivity/w1_exact/figures/cv_fold0_i0_rolling_rv_with_w1_classes.png` and `data/outputs/H13_overlap_rv_sensitivity/w1_exact/figures/cv_fold0_i1_rolling_rv_with_w1_classes.png`.

### W1 verdict and limits

Within this bounded experiment, the exact marginal W1 partition is fairly consistent between the two training sampling schemes, with higher average ARI for i1 than i0. Overlap training has slightly higher average silhouette, but nearest-medoid distances are also slightly higher and fold-level results vary. The data therefore do not establish that overlap sampling is preferable. The W1 geometry is sensitive to distribution shifts in each dv channel while discarding within-window row order; averaging channel-wise marginals also discards cross-channel dependence. No targets, VALID, or is_scored fields were read, and no predictive or market-regime claim was tested.

W1 artifacts: config notebooks/configs/h13_overlap_w1_exact.yaml; runner scripts/research/h13_overlap_w1_exact.py; executed notebook notebooks/experiments/H13_overlap_rv_sensitivity.ipynb; derived outputs remain in the ignored data/outputs/H13_overlap_rv_sensitivity/w1_exact/ directory.
