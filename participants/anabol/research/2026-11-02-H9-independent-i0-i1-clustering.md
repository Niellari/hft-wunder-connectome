# H9: Independent `i0` and `i1` clustering

**Run date:** 2026-11-02  
**Status:** user-approved H9 completed. H8 cache was read-only. No Git operations.

## Question and design

H9 asks whether the two four-field instrument blocks (`i0` and `i1`) form separately reproducible unsupervised partitions, and how their labels align on matched objects. The approved design fit each block independently with W1 on its four raw `dv` marginals and with H7 R/V on its two block coordinates. It compared whole 20,000-row sequences (“batches”) and nonoverlapping 100-row windows, with k=1,2,3,4. Whole sequences were held out by the same five row-group folds as H8. Both instrument fits used identical sampled training object IDs and seeds within each fold and scale. R/V standardizers and medoids were fitted separately per instrument on each fold’s train sample.

Input: `notebooks/experiments/data1/train.parquet`  
SHA-256, verified before H9 and recorded by H8: `4a7756449a4bcf272cf715bb405a2152987041605f6c1cce650243ab2abf4e81`  
H8 cache: `data/outputs/H8_dv_window_clustering/full_train/` (`full_train_complete`, source SHA matches). No raw full-data feature scan was rerun; H9 reused the validated H8 profiles, R/V arrays, sequence indices, folds, and pooled H7 scales. It read selected row groups only for the per-instrument exact W1 audit.

H8 runner/config SHA-256: `5c3880506e53e4f1aed755f545a562120575f27b0cccc5421cde8b637f1a46fc` / `f72b38c186dc416fb504f664a2c38f2146d1c6a1b8f97ec5127bd5728e8371cf`  
H9 runner/config SHA-256: `1b31214a3965c2f4b764216b39bd1ff1cfb2fc93d8b830504516db63758f0a3b` / `2511fd9da6294bb84b166d9b0e0dc3d74c01a320bf0b546dc35fa10c92b938ad`  
Seed: `20261102`. H7 scale formula: `H7_pooled_RMS_increment_by_dv_index_equal_weight_over_train_sequences_and_i0_i1`. Runtime: Python 3.12.2; NumPy 1.26.4, SciPy 1.13.1, pandas 2.1.4, PyArrow 16.1.0, scikit-learn 1.6.1. No dependencies installed.

The five folds contain 2122, 2122, 2121, 2121, 2121 whole sequences. `need_prediction` and sequence ordering were validated in H8; targets, `VALID`, and `is_scored` were not read. There are no physical timestamps. Each window has 99 internal row transitions.

## W1 approximation gate

For each instrument, W1 uses the fixed H8 quantile grid and matching train-only pooled H7 scales, sliced to that instrument’s four `dv` channels. The per-instrument grid distances were compared with exact empirical W1 on 10 heldout batch objects and 20 heldout windows from 10 whole sequences, against fold-0 medoids at k=2,3,4. The fixed acceptance gates were Spearman ≥0.99 and nearest-medoid agreement ≥0.95.

| Instrument | Scale | k | Spearman grid vs exact | Nearest-medoid agreement | Gate |
|---|---|---:|---:|---:|---|
| i0 | batch | 2 | 0.9940 | 1.00 | pass |
| i0 | batch | 3 | 0.9942 | 1.00 | pass |
| i0 | batch | 4 | 0.9968 | 1.00 | pass |
| i1 | batch | 2 | 0.9970 | 1.00 | pass |
| i1 | batch | 3 | 0.9978 | 1.00 | pass |
| i1 | batch | 4 | 0.9946 | 0.90 | fail |
| i0 | window | 2 | 0.9747 | 0.95 | fail |
| i0 | window | 3 | 0.9764 | 0.95 | fail |
| i0 | window | 4 | 0.9884 | 0.80 | fail |
| i1 | window | 2 | 0.9941 | 0.95 | pass |
| i1 | window | 3 | 0.9966 | 0.95 | pass |
| i1 | window | 4 | 0.9985 | 0.95 | pass |

The W1 approximation gate failed for both instrument branches: `i0` misses the window gate for all k; `i1` misses the batch k=4 assignment gate. The runner therefore excluded the entire W1 branch for each instrument and did not retune the grids or reuse this audit to tune them. This is a constraint on the fixed grid approximation assessed on a small audit sample; it does **not** refute the scientific idea of independent marginal W1 clustering. The valid R/V analyses for both instruments were retained. No W1 full-fold clusters, labels, or medoid conclusions are reported.

## R/V heldout results

For an instrument block, R is the fraction of within-object row transitions where any of its four `dv` fields changes (99 transitions per 100-row window; 19,999 for a full 20,000-row sequence). V is the mean H7-standardized block L2 increment, including zero transitions. Clustering uses `[R,V]`. Instrument-specific mean/std scalers are fitted on the training objects only. k=1 is the one-cluster baseline.

Each fold’s silhouette is a heldout sample-mean; cells show the median of five fold means and min–max range. Distortion is each fold’s mean distance to its assigned medoid, summarized by median and range; values are method-specific. “Smallest cluster n” is the smallest heldout cluster count within each fold, summarized by median and range. Stability is pairwise ARI median / q05 across sequence subsamples.

| Scale | Instrument | k | Heldout silhouette median (range) | Heldout distance median (range) | Smallest cluster n median (range) | Stability ARI median / q05 |
|---|---|---:|---:|---:|---:|---:|
| batch | i0 | 1 | — | 1.0962 (1.0422–1.1333) | 2121 (2121–2122) | — |
| batch | i0 | 2 | 0.651 (0.638–0.688) | 0.5782 (0.5659–0.6120) | 637 (603–641) | 0.874 / 0.600 |
| batch | i0 | 3 | 0.526 (0.503–0.550) | 0.4231 (0.4060–0.4437) | 480 (464–513) | 0.613 / 0.288 |
| batch | i0 | 4 | 0.529 (0.506–0.545) | 0.3376 (0.3277–0.3643) | 348 (276–440) | 0.493 / 0.345 |
| batch | i1 | 1 | — | 1.2065 (1.1619–1.2317) | 2121 (2121–2122) | — |
| batch | i1 | 2 | 0.649 (0.586–0.678) | 0.5878 (0.5619–0.5905) | 945 (941–972) | 0.808 / 0.497 |
| batch | i1 | 3 | 0.600 (0.577–0.627) | 0.4175 (0.3998–0.4239) | 544 (490–589) | 0.462 / 0.335 |
| batch | i1 | 4 | 0.522 (0.512–0.562) | 0.3286 (0.3180–0.3333) | 436 (383–492) | 0.545 / 0.412 |
| window | i0 | 1 | — | 1.1362 (1.0296–1.2138) | 424200 (424200–424400) | — |
| window | i0 | 2 | 0.611 (0.573–0.628) | 0.6349 (0.5750–0.6785) | 174834 (149985–192032) | 0.793 / 0.532 |
| window | i0 | 3 | 0.564 (0.555–0.588) | 0.4307 (0.3873–0.4576) | 93518 (80993–106472) | 0.895 / 0.549 |
| window | i0 | 4 | 0.574 (0.553–0.586) | 0.3274 (0.2944–0.3564) | 59012 (54682–81282) | 0.792 / 0.534 |
| window | i1 | 1 | — | 1.1371 (1.1254–1.1688) | 424200 (424200–424400) | — |
| window | i1 | 2 | 0.652 (0.647–0.674) | 0.5570 (0.5470–0.5667) | 163880 (156315–169596) | 0.934 / 0.849 |
| window | i1 | 3 | 0.622 (0.606–0.628) | 0.3783 (0.3734–0.3844) | 91128 (88051–97036) | 0.841 / 0.687 |
| window | i1 | 4 | 0.598 (0.570–0.608) | 0.2884 (0.2845–0.2933) | 66750 (60942–75095) | 0.896 / 0.720 |

In this run, heldout distance declined as k increased in each R/V setting. Larger k has more flexibility; the observed decline is not evidence by itself that the larger-k model is better. Silhouette and stability vary by instrument and scale. Batch silhouettes peak at k=2 for both instruments, and window silhouettes also peak at k=2; resampling stability does not align on a single k across all settings. No winner k is selected.

## Cross-instrument label alignment

For each heldout fold, i0 and i1 are separately clustered and compared on the same heldout objects. ARI is permutation-invariant; contingency matrices are saved in `cross_coin_contingencies.csv` with i0 clusters as rows and i1 clusters as columns. k=1 gives the trivial ARI=1 and is omitted below as evidence.

| Scale | k | Matched-heldout ARI median (range) | Folds |
|---|---:|---:|---:|
| batch | 2 | 0.048 (0.027–0.055) | 5 |
| batch | 3 | 0.093 (0.055–0.105) | 5 |
| batch | 4 | 0.085 (0.076–0.103) | 5 |
| window | 2 | 0.003 (-0.003–0.006) | 5 |
| window | 3 | 0.045 (0.041–0.052) | 5 |
| window | 4 | 0.078 (0.074–0.087) | 5 |

These low ARIs indicate weak alignment between the i0 and i1 label partitions on matched heldout objects. They do not establish statistical or physical independence: both instruments are measured within the same sequences, no independent-channel null was tested, and cluster labels are descriptive. The k=1 baseline is degenerate.

## Full-TRAIN k=3 medoids and prevalence

The following are separate all-TRAIN descriptive fits using the all-TRAIN pooled scale; they are not out-of-fold labels. Cluster IDs are arbitrary within each independent fit.

| Scale | Instrument | Cluster | R medoid | V medoid |
|---|---|---:|---:|---:|
| batch | i0 | 0 | 0.348 | 1.453 |
| batch | i0 | 1 | 0.164 | 0.657 |
| batch | i0 | 2 | 0.081 | 0.321 |
| batch | i1 | 0 | 0.516 | 1.926 |
| batch | i1 | 1 | 0.090 | 0.352 |
| batch | i1 | 2 | 0.279 | 1.083 |
| window | i0 | 0 | 0.162 | 0.669 |
| window | i0 | 1 | 0.000 | 0.000 |
| window | i0 | 2 | 0.424 | 1.749 |
| window | i1 | 0 | 0.000 | 0.000 |
| window | i1 | 1 | 0.596 | 2.297 |
| window | i1 | 2 | 0.253 | 0.981 |

The R/V medoids vary in update incidence and standardized update magnitude within each instrument. For windows, one medoid per instrument is the all-zero R=V point; batch medoids are nonzero. These coordinate profiles do not identify physical state, direction, or a person.

Full-TRAIN k=3 cluster shares (ascending within each fit):

| Scale | Instrument | Cluster shares |
|---|---|---|
| batch | i0 | 0.232, 0.339, 0.430 |
| batch | i1 | 0.275, 0.286, 0.439 |
| window | i0 | 0.221, 0.386, 0.393 |
| window | i1 | 0.271, 0.294, 0.436 |

## Batch and window composition

For all-TRAIN k=3 descriptive labels, each sequence’s 200 window labels were compared with its one batch label. The table shows batch-versus-modal-window ARI and window-label entropy. Entropy is positive for almost all sequences, indicating that window assignments often mix within a batch; batch/window ARI does not mean the entire sequence is homogeneous.

| Instrument | Batch vs modal-window ARI | Mean window entropy | Median entropy | Zero-entropy sequences | Median dominant-window share |
|---|---:|---:|---:|---:|---:|
| i0 | 0.640 | 0.809 | 0.846 | 1 / 10,607 | 0.59 |
| i1 | 0.655 | 0.747 | 0.805 | 31 / 10,607 | 0.63 |

## Resampling stability

Stability used 10 subsamples of 50 whole sequences, predicted onto the same 100 H8 anchor sequences held out from fitting. The same source sequences are 100 batch anchors or 20,000 windows nested within those 100 sequences; windows are repeated objects, not independent sequences. Values are descriptive ARI median and 5th percentile, not confidence intervals or significance tests.

| Scale | Instrument | k | Pairwise ARI median | Pairwise ARI q05 | Anchor objects |
|---|---|---:|---:|---:|---:|
| batch | i0 | 2 | 0.874 | 0.600 | 100 |
| batch | i0 | 3 | 0.613 | 0.288 | 100 |
| batch | i0 | 4 | 0.493 | 0.345 | 100 |
| window | i0 | 2 | 0.793 | 0.532 | 20000 |
| window | i0 | 3 | 0.895 | 0.549 | 20000 |
| window | i0 | 4 | 0.792 | 0.534 | 20000 |
| batch | i1 | 2 | 0.808 | 0.497 | 100 |
| batch | i1 | 3 | 0.462 | 0.335 | 100 |
| batch | i1 | 4 | 0.545 | 0.412 | 100 |
| window | i1 | 2 | 0.934 | 0.849 | 20000 |
| window | i1 | 3 | 0.841 | 0.687 | 20000 |
| window | i1 | 4 | 0.896 | 0.720 | 20000 |

## Interpretation and limits

- The R/V partitions differ across i0 and i1, but low matched-object ARI only means weak label-partition alignment under these separate fitted models. It does not demonstrate independent physical processes.
- R/V retains zero-activity objects; no denominator epsilon, imputation, or deletion of all-zero windows was used. V is standardized relative to pooled H7 scales, then the two per-coin model coordinates receive train-only standard scaling.
- W1 is excluded because the fixed grid did not pass every per-instrument scale/k audit criterion. The sample was small, so this approximation gate is a constraint on these grid-based W1 results, not a scientific rejection of W1 clustering.
- Anonymous fields, no timestamps, and no target or scored-row information were used. There is no evidence here about identity, trade direction, true volatility, stationarity, null models, external validity, or predictive value.
- `cv_labels.npz` contains out-of-fold labels per unit/instrument/method/k with fold-local IDs. `full_fit_labels.npz` is a separate all-TRAIN descriptive fit. Do not pool fold IDs as shared categories.

## Artifacts and checks

- Runner: `scripts/research/h9_independent_i0_i1_clustering.py`
- Config: `notebooks/configs/h9_independent_i0_i1_clustering.yaml`
- Outputs and figures: `data/outputs/H9_independent_i0_i1_clustering/`
- Notebook: `notebooks/experiments/H9_independent_i0_i1_clustering.ipynb`

Integrity checks passed: source/code/config hashes, H8 cache completion, cached shapes and fold assignment, row-order mapping, complete k-specific OOF labels, and expected output counts. The `.running` marker is absent; H8 files were not modified. No test suite was run; only analysis accounting and output integrity checks were performed.

**Open next-step decision:** if marginal W1 remains useful, decide whether to pursue exact distances or a separately validated approximation on a fresh audit sample; otherwise retain R/V comparison as descriptive evidence. This run does not choose between those options.
