# H11: Reciprocal half-split W1 clustering

**Status:** the user-authorized H11 run is complete. The experiment fit independent raw-`dv` marginal W1 models for `i0` and `i1`, at batch and non-overlapping 100-row-window scales, for k=1,2,3,4 in both reciprocal directions. H8 and H9 were read-only. H10 was not modified. The H10 approximation gate was explicitly ignored as authorized; H11 did not calculate exact W1 or tune the fixed grids.

## Question and interpretation boundary

Does a descriptive W1 partition fitted on one half of the stored sequences assign the opposite half into useful empirical groupings, and do those groupings remain stable under whole-sequence resampling? Batch and window clusters are separate estimands. The two directions use separate medoids, labels, and training-only scales; cluster IDs are never compared across directions. They are reciprocal evaluations on complementary halves of the same dataset, not statistically independent replications. `row_group_index % 2` is a shuffled storage split, not chronological time.

These are unsupervised feature summaries. This report does not assign person identities, trade direction, physical volume, volatility regimes, stationarity, or predictive value.

## Provenance and split

- Source TRAIN SHA-256: `4a7756449a4bcf272cf715bb405a2152987041605f6c1cce650243ab2abf4e81`; 10,607 row groups, 20,000 rows each. The full source hash was recomputed before and after the run.
- Direction A→B: train row groups 0 mod 2 (5,304 sequences), evaluate 1 mod 2 (5,303). Direction B→A reverses these roles (5,303 train; 5,304 heldout).
- For a heldout half h, H11 uses `H7 scales_for_evaluation_fold[h][dv]`, learned only on the opposite half and pooled equally over i0/i1. A→B uses `[1.2339549668988927, 0.90633838637111, 0.9229732040157684, 1.2604675164053754]`; B→A uses `[1.2285230031189416, 0.9031846307167588, 0.9193842908095541, 1.2553339549450826]`.
- H7 current runner/config SHA-256: `65889e1983d1c2cbb9783dcda98bb124f5cbb175cfafacdfaa55c4170c10f93f` / `5ae29fc4c9c16693cc6f2d3d6aac0c1a1bc139d65a8d1aa9f0ba82de44b4a03c`. H7 scale summary/cache SHA-256: `06f5c122b314c135cfadf2340db9b22cf57d786cadae1c71cc4bb19333f13bbf` / `4c2ef1ee38a86edbb5934921d6cf71ddd51e4d7246a2b3c942431fd48d670459`.
- H8 runner/config SHA-256: `5c3880506e53e4f1aed755f545a562120575f27b0cccc5421cde8b637f1a46fc` / `f72b38c186dc416fb504f664a2c38f2146d1c6a1b8f97ec5127bd5728e8371cf`. H8 full summary SHA-256: `a6f1efe5cd4138459c8479abcf085bc8523f6dad4d533daf4c5590ede0961baf`. Profile caches were batch 10,607×8×64 and windows 2,121,400×8×16; sequence ordering matched H7 and the split assertions passed.
- H9 method runner/config SHA-256: `1b31214a3965c2f4b764216b39bd1ff1cfb2fc93d8b830504516db63758f0a3b` / `2511fd9da6294bb84b166d9b0e0dc3d74c01a320bf0b546dc35fa10c92b938ad`. H11 fit-runner SHA-256: `eb18a930ae3f258c24e8aa1ab4525058b493b0a7386688abce61949392a0ccd5`; updated reporting-runner SHA-256: `7f5901f3f868642ead4c15a411816a4ea7e0d55cea089bbeea9d752a8d66cb3f`; config SHA-256: `3a67f6c18ff050a81e633075a34323a41ca85c7da3735f2b628e384cbbbcd6a8`. The reporting-code change computes composition ARIs from saved labels only; the fit hash identifies the code that produced the models. Seed: `20261104`.
- Provenance details, split-specific scales/seeds, feature-cache hashes, and output hashes are in `summary.json`.

## Method

The only geometry was the fixed H8 quantile-grid W1 approximation: 64 quantile points for full batches and 16 for windows. H7 supplies four distinct RMS-increment scales, one per `dv` index; each index's scale is pooled equally over i0/i1 and shared between the corresponding channel in both instruments. The H10 exact-vs-grid gate was not applied; no exact-W1 calculation or grid modification occurred.

Each model used H9's fitting caps and method: at most 1,000 sampled batch objects for fitting; for windows, 50 sampled windows from each of up to 100 training sequences (5,000 objects); 3 k-medoids restarts and up to 30 iterations. The deterministic fit seed is shared between i0/i1 within a direction×scale so their heldout objects are matched.

Heldout mean and median distortion use **all** heldout objects. Silhouette uses H9's deterministic heldout sample: 100 batch objects or 100 sequences×10 window objects; k=1 has no silhouette. Cluster shares/counts include all heldout assignments. Stability uses 10 train resamples of 50 whole sequences per direction, compared on fixed 100-sequence heldout anchors (100 batches and the same 10 selected windows per anchor sequence for both instruments). Each stability row summarizes the 45 pairwise ARIs among those 10 fits.

## Heldout results

Distances are normalized grid-W1 distances in the fixed channel scales; lower values across different representations are not directly comparable. The table gives all 32 direction×scale×instrument×k fits. Silhouette is a sample statistic; k=1 is N/A. The smallest cluster share is among heldout objects.

| direction | scale | instrument | k | sampled training objects used for fitting | heldout objects | mean / median distortion | silhouette sample | minimum cluster share |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| A_to_B | batch | i0 | 1 | 1000 | 5303 | 0.13795 / 0.10051 | — | 1.000 |
| A_to_B | batch | i0 | 2 | 1000 | 5303 | 0.07992 / 0.07116 | 0.607 | 0.285 |
| A_to_B | batch | i0 | 3 | 1000 | 5303 | 0.06366 / 0.05086 | 0.443 | 0.237 |
| A_to_B | batch | i0 | 4 | 1000 | 5303 | 0.05591 / 0.04683 | 0.410 | 0.136 |
| A_to_B | batch | i1 | 1 | 1000 | 5303 | 0.24148 / 0.20699 | — | 1.000 |
| A_to_B | batch | i1 | 2 | 1000 | 5303 | 0.13276 / 0.10569 | 0.619 | 0.464 |
| A_to_B | batch | i1 | 3 | 1000 | 5303 | 0.10556 / 0.08905 | 0.514 | 0.256 |
| A_to_B | batch | i1 | 4 | 1000 | 5303 | 0.09312 / 0.06611 | 0.403 | 0.232 |
| A_to_B | window | i0 | 1 | 5000 | 1060600 | 0.19409 / 0.12682 | — | 1.000 |
| A_to_B | window | i0 | 2 | 5000 | 1060600 | 0.12438 / 0.09179 | 0.493 | 0.480 |
| A_to_B | window | i0 | 3 | 5000 | 1060600 | 0.09393 / 0.05314 | 0.524 | 0.274 |
| A_to_B | window | i0 | 4 | 5000 | 1060600 | 0.08055 / 0.05288 | 0.546 | 0.089 |
| A_to_B | window | i1 | 1 | 5000 | 1060600 | 0.32407 / 0.18569 | — | 1.000 |
| A_to_B | window | i1 | 2 | 5000 | 1060600 | 0.18951 / 0.15287 | 0.617 | 0.414 |
| A_to_B | window | i1 | 3 | 5000 | 1060600 | 0.15243 / 0.12390 | 0.554 | 0.204 |
| A_to_B | window | i1 | 4 | 5000 | 1060600 | 0.13558 / 0.08439 | 0.531 | 0.182 |
| B_to_A | batch | i0 | 1 | 1000 | 5304 | 0.13905 / 0.09804 | — | 1.000 |
| B_to_A | batch | i0 | 2 | 1000 | 5304 | 0.07951 / 0.06893 | 0.644 | 0.291 |
| B_to_A | batch | i0 | 3 | 1000 | 5304 | 0.06355 / 0.05291 | 0.509 | 0.230 |
| B_to_A | batch | i0 | 4 | 1000 | 5304 | 0.05607 / 0.04786 | 0.492 | 0.122 |
| B_to_A | batch | i1 | 1 | 1000 | 5304 | 0.24719 / 0.20562 | — | 1.000 |
| B_to_A | batch | i1 | 2 | 1000 | 5304 | 0.13494 / 0.11091 | 0.578 | 0.443 |
| B_to_A | batch | i1 | 3 | 1000 | 5304 | 0.10801 / 0.09440 | 0.492 | 0.276 |
| B_to_A | batch | i1 | 4 | 1000 | 5304 | 0.09614 / 0.06828 | 0.377 | 0.229 |
| B_to_A | window | i0 | 1 | 5000 | 1060800 | 0.19568 / 0.12761 | — | 1.000 |
| B_to_A | window | i0 | 2 | 5000 | 1060800 | 0.12267 / 0.10077 | 0.541 | 0.376 |
| B_to_A | window | i0 | 3 | 5000 | 1060800 | 0.09446 / 0.05473 | 0.499 | 0.260 |
| B_to_A | window | i0 | 4 | 5000 | 1060800 | 0.08159 / 0.05240 | 0.513 | 0.084 |
| B_to_A | window | i1 | 1 | 5000 | 1060800 | 0.32915 / 0.18815 | — | 1.000 |
| B_to_A | window | i1 | 2 | 5000 | 1060800 | 0.19459 / 0.16867 | 0.578 | 0.388 |
| B_to_A | window | i1 | 3 | 5000 | 1060800 | 0.15711 / 0.12694 | 0.515 | 0.197 |
| B_to_A | window | i1 | 4 | 5000 | 1060800 | 0.13944 / 0.08707 | 0.476 | 0.151 |

Heldout mean distortion decreased as k rose in every displayed direction×scale×instrument run; this reflects the added medoid flexibility and does not establish that a larger k is a better model. Batch and window fits are intentionally separate and their labels need not agree.

All medoid quantile profiles are saved in `medoid_profiles.csv`; they are empirical raw-`dv` channel profiles, not semantic cluster names. `cluster_shares.csv` gives the size and sequence coverage of every heldout cluster. `heldout_labels.npz` stores complete heldout label arrays for every direction×scale×instrument×k.

## Stability and alignment

Stability is pairwise ARI across 10 whole-sequence training resamples, evaluated on fixed common anchors within each direction. The table omits k=1 because its ARI=1 is a trivial baseline.

| direction | scale | instrument | k | median pairwise ARI | fifth percentile ARI | common anchor objects |
|---|---|---|---:|---:|---:|---:|
| A_to_B | batch | i0 | 2 | 0.879 | 0.732 | 100 |
| A_to_B | batch | i0 | 3 | 0.591 | 0.338 | 100 |
| A_to_B | batch | i0 | 4 | 0.479 | 0.298 | 100 |
| A_to_B | window | i0 | 2 | 0.846 | 0.545 | 1000 |
| A_to_B | window | i0 | 3 | 0.873 | 0.702 | 1000 |
| A_to_B | window | i0 | 4 | 0.937 | 0.775 | 1000 |
| A_to_B | batch | i1 | 2 | 0.882 | 0.737 | 100 |
| A_to_B | batch | i1 | 3 | 0.673 | 0.423 | 100 |
| A_to_B | batch | i1 | 4 | 0.529 | 0.406 | 100 |
| A_to_B | window | i1 | 2 | 0.945 | 0.873 | 1000 |
| A_to_B | window | i1 | 3 | 0.772 | 0.537 | 1000 |
| A_to_B | window | i1 | 4 | 0.735 | 0.621 | 1000 |
| B_to_A | batch | i0 | 2 | 0.737 | 0.308 | 100 |
| B_to_A | batch | i0 | 3 | 0.477 | 0.299 | 100 |
| B_to_A | batch | i0 | 4 | 0.477 | 0.324 | 100 |
| B_to_A | window | i0 | 2 | 0.922 | 0.484 | 1000 |
| B_to_A | window | i0 | 3 | 0.870 | 0.616 | 1000 |
| B_to_A | window | i0 | 4 | 0.787 | 0.601 | 1000 |
| B_to_A | batch | i1 | 2 | 0.845 | 0.637 | 100 |
| B_to_A | batch | i1 | 3 | 0.675 | 0.379 | 100 |
| B_to_A | batch | i1 | 4 | 0.574 | 0.315 | 100 |
| B_to_A | window | i1 | 2 | 0.941 | 0.788 | 1000 |
| B_to_A | window | i1 | 3 | 0.938 | 0.796 | 1000 |
| B_to_A | window | i1 | 4 | 0.786 | 0.585 | 1000 |

For k=2–4, median stability ranged from 0.477 to 0.945 across direction×scale×instrument cells, with fifth percentiles from 0.298 to 0.873. The level varies with the fitting direction and representation, so the result does not support one universal stability claim.

Cross-coin ARI compares independently fitted i0 and i1 labels only on matched heldout objects **within one direction**. k=1 is omitted below as a trivial agreement baseline.

| direction | scale | k | i0 vs i1 ARI | matched heldout objects |
|---|---|---:|---:|---:|
| A_to_B | batch | 2 | 0.0757 | 5303 |
| A_to_B | batch | 3 | 0.0880 | 5303 |
| A_to_B | batch | 4 | 0.0911 | 5303 |
| A_to_B | window | 2 | 0.0039 | 1060600 |
| A_to_B | window | 3 | 0.0534 | 1060600 |
| A_to_B | window | 4 | 0.0717 | 1060600 |
| B_to_A | batch | 2 | 0.0593 | 5304 |
| B_to_A | batch | 3 | 0.0711 | 5304 |
| B_to_A | batch | 4 | 0.0693 | 5304 |
| B_to_A | window | 2 | -0.0028 | 1060800 |
| B_to_A | window | 3 | 0.0486 | 1060800 |
| B_to_A | window | 4 | 0.0641 | 1060800 |

For k=2–4 these ARIs range from −0.0028 to 0.0911, indicating weak alignment between the independently fitted label partitions in this audit. This does not establish statistical independence of the channels.

## Batch and window composition

For each heldout sequence, the batch label is compared with the **modal** label across its 200 windows. The table reports adjusted Rand index (ARI) across matched sequences; ARI is invariant to arbitrary label permutations. Entropy describes each sequence's distribution of window labels in bits. Raw contingency rows/columns and per-sequence labels are retained as diagnostics only: IDs from independently fitted batch and window models are arbitrary, so raw ID equality and contingency-cell identity are not interpretable.

| direction | instrument | k | batch vs modal-window ARI | mean window entropy (bits) | median window entropy (bits) |
|---|---|---:|---:|---:|---:|
| A_to_B | i0 | 1 | 1.0000 | 0.000 | 0.000 |
| A_to_B | i0 | 2 | 0.5558 | 0.725 | 0.803 |
| A_to_B | i0 | 3 | 0.6262 | 1.185 | 1.263 |
| A_to_B | i0 | 4 | 0.4764 | 1.408 | 1.472 |
| A_to_B | i1 | 1 | 1.0000 | 0.000 | 0.000 |
| A_to_B | i1 | 2 | 0.8039 | 0.621 | 0.669 |
| A_to_B | i1 | 3 | 0.5838 | 1.027 | 1.143 |
| A_to_B | i1 | 4 | 0.3826 | 1.400 | 1.513 |
| B_to_A | i0 | 1 | 1.0000 | 0.000 | 0.000 |
| B_to_A | i0 | 2 | 0.9298 | 0.679 | 0.707 |
| B_to_A | i0 | 3 | 0.6752 | 1.181 | 1.248 |
| B_to_A | i0 | 4 | 0.5735 | 1.406 | 1.467 |
| B_to_A | i1 | 1 | 1.0000 | 0.000 | 0.000 |
| B_to_A | i1 | 2 | 0.8012 | 0.610 | 0.669 |
| B_to_A | i1 | 3 | 0.5533 | 1.030 | 1.155 |
| B_to_A | i1 | 4 | 0.3261 | 1.391 | 1.513 |

For k=2–4, batch-to-modal-window ARI ranges from 0.326 to 0.930, while mean sequence-level window entropy ranges from 0.610 to 1.408 bits. The k=2 direction contrast is notable: i1 ARI is 0.804 A→B and 0.801 B→A, whereas i0 is 0.556 A→B and 0.930 B→A. The directions reuse complementary halves of the same dataset, so this asymmetry is descriptive and not an independent replication. Positive entropy indicates within-sequence mixtures; ARI measures how well batch partitions align with modal window partitions without relying on label IDs. For i0 k=2, saved batch medoid profiles are very similar across directions (label-free normalized mean L1≈0.0087); the flat-grid window medoid is identical, while the nonflat window medoid's mean absolute deviation from its channel median is 0.3021 A→B versus 0.4360 B→A. This suggests that window prototype/fit sensitivity could contribute, but these saved profiles cannot distinguish sample-selection effects from a local optimum; a separate controlled check would be needed. The raw contingency matrix and per-sequence labels are kept only for diagnostics, with arbitrary-ID caveats in both CSVs.

## Limits and next choice

- Reciprocal directions reuse the same dataset with complementary train/heldout halves. They are dependent evaluations, not statistically independent replications or time-forward validation; row-group parity is storage order, not a physical timestamp.
- Grid-W1 distances are approximate. H11 deliberately did not evaluate exact W1 or apply H10's approximation gate, so it cannot claim grid fidelity.
- Silhouette covers only the deterministic H9 sample. Stability is based on 10 resamples and 100 fixed anchor sequences per direction; it is descriptive, not a confidence interval or cluster-validity test.
- Cross-coin ARI measures partition alignment, not independence. No labels are pooled across directions.
- The H7/H8/H9 caches were read-only. No H8/H9/H10 output or Git state was changed.

**Open next step:** decide whether the next analysis should focus on interpreting stable within-instrument partitions, or evaluate a shared i0/i1 representation. Any new predictive or time-forward claim would need a separate validation design.
