# H8: `dv` clustering across full batches and 100-row windows

**Run date:** 2026-11-02  
**Scope:** descriptive unsupervised analysis of H7 `dv` fields; no target, score, or identity interpretation.

## Question and data

Compare two unsupervised representations at two object scales: full 20,000-row sequences (“batches”) and nonoverlapping 100-row windows. Each sequence contains 20,000 ordered rows; each window contains 99 internal differences. The input had 10,607 sequences and yielded 2,121,400 windows. The `need_prediction` mask was checked; target fields, `VALID`, and `is_scored` were not read. Row order is available, but there is no physical timestamp.

Input: `notebooks/experiments/data1/train.parquet`  
SHA-256 (before and after): `4a7756449a4bcf272cf715bb405a2152987041605f6c1cce650243ab2abf4e81`

## Methods

Two feature spaces were run separately:

1. **W1:** each object is represented by the empirical raw-value distribution of each of eight named `dv` channels (four per instrument). Object distance is the equally weighted mean of eight marginal 1D Wasserstein distances, each normalized by the corresponding train-only H7 pooled RMS-increment scale. The same scale per `dv` index is shared across instruments. A fixed quantile grid approximates the distances (64 points for batches, 16 for windows), with k-medoids/CLARA and nearest-medoid assignment. There is no per-object scaling. W1 compares marginal distributions and ignores within-object order and cross-channel dependence.
2. **Update incidence/activity:** for each four-channel instrument block, R is the fraction of row transitions where any `dv` field changes; V is mean standardized block L2 increment including zero transitions. Clustering uses `[i0_R, i0_V, i1_R, i1_V]`. `V_active` is descriptive only and undefined when R=0. All-zero activity windows remain represented by R=V=0.

For each representation and scale, k=1 is a one-cluster baseline; k=2,3,4 are candidate partitions. Batch medoid fitting is capped at 1,000 training sequences. Window prototypes use 50 windows from each of 100 training sequences. Five folds hold out entire sequences, assigned by `row_group_index % 5`; fold sizes are 2122, 2122, 2121, 2121, 2121. Feature scales are computed on the training sequences for each fold and applied consistently to train and heldout objects. Heldout metric rows and `cv_labels.npz` are out-of-fold by whole sequence; fold-local cluster IDs are not aligned and must not be pooled as though labels were shared. `full_fit_labels.npz` is a separate descriptive fit to all TRAIN objects, not out-of-fold validation.

The scale definition is H7 pooled RMS increments by `dv` index:

`s_j^2 = (1/(2*|train sequences|)) * sum_g sum_i mean_t[(delta dv[g,t,i,j])^2]`

The pilot quantile-grid audit passed its preregistered gates (nearest-medoid agreement ≥0.95, Spearman rank ≥0.99). The audit was small: 20 windows from 10 heldout sequences and 10 batches, compared to medoids. It supports the chosen approximation in that audit, not exact-distance equivalence for every object. Grid sizes were 16 (windows) and 64 (batches).

## Heldout comparisons across k

Cells show the median over five heldout folds (min–max in parentheses). Each fold’s silhouette is itself the heldout sample-mean; the table reports the median of five fold means, not a pooled or per-object median. Distortion is each fold’s mean heldout distance to the assigned medoid, summarized the same way; its absolute magnitude is method-specific and should not be compared between W1 and R/V. Minimum cluster count/share are fold-level minima across clusters. k=1 has no silhouette; ARI is not applicable.

| Scale | Representation | k | Fold-median heldout silhouette (fold mean; range) | Heldout distortion ↓ | Smallest cluster count | Smallest cluster share | Stability ARI median / q05* |
|---|---|---:|---:|---:|---:|---:|---:|
| batch | W1 | 1 | — | 0.1917 (0.1897–0.1943) | 2121 (2121–2122) | 1.000 (1.000–1.000) | — |
| batch | W1 | 2 | 0.434 (0.427–0.456) | 0.1348 (0.1335–0.1377) | 971 (942–1058) | 0.458 (0.444–0.499) | 0.573 / 0.129 |
| batch | W1 | 3 | 0.439 (0.398–0.457) | 0.1062 (0.1045–0.1084) | 512 (478–533) | 0.241 (0.225–0.251) | 0.762 / 0.395 |
| batch | W1 | 4 | 0.390 (0.364–0.434) | 0.0950 (0.0924–0.0977) | 461 (304–503) | 0.217 (0.143–0.237) | 0.575 / 0.460 |
| window | W1 | 1 | — | 0.2614 (0.2587–0.2636) | 424200 (424200–424400) | 1.000 (1.000–1.000) | — |
| window | W1 | 2 | 0.422 (0.418–0.443) | 0.1941 (0.1926–0.1974) | 171680 (153171–182814) | 0.405 (0.361–0.431) | 0.830 / 0.659 |
| window | W1 | 3 | 0.355 (0.343–0.375) | 0.1632 (0.1588–0.1641) | 123913 (111774–126410) | 0.292 (0.263–0.298) | 0.778 / 0.407 |
| window | W1 | 4 | 0.368 (0.350–0.382) | 0.1462 (0.1444–0.1471) | 80055 (55618–87703) | 0.189 (0.131–0.207) | 0.636 / 0.525 |
| batch | RV | 1 | — | 1.8173 (1.7703–1.8433) | 2121 (2121–2122) | 1.000 (1.000–1.000) | — |
| batch | RV | 2 | 0.474 (0.343–0.546) | 1.3453 (1.3383–1.3550) | 553 (529–936) | 0.261 (0.249–0.441) | 0.242 / -0.069 |
| batch | RV | 3 | 0.531 (0.505–0.550) | 0.9018 (0.8884–0.9102) | 527 (478–533) | 0.248 (0.225–0.251) | 0.831 / 0.431 |
| batch | RV | 4 | 0.466 (0.440–0.475) | 0.7608 (0.7584–0.7828) | 483 (418–509) | 0.228 (0.197–0.240) | 0.528 / 0.392 |
| window | RV | 1 | — | 1.7846 (1.7631–1.8491) | 424200 (424200–424400) | 1.000 (1.000–1.000) | — |
| window | RV | 2 | 0.361 (0.328–0.409) | 1.3217 (1.2955–1.3643) | 164664 (162600–189374) | 0.388 (0.383–0.446) | 0.304 / -0.016 |
| window | RV | 3 | 0.490 (0.450–0.505) | 0.9559 (0.9464–1.0112) | 116559 (115123–124278) | 0.275 (0.271–0.293) | 0.830 / 0.698 |
| window | RV | 4 | 0.420 (0.378–0.444) | 0.8316 (0.8131–0.8665) | 73534 (65128–98794) | 0.173 (0.153–0.233) | 0.792 / 0.507 |

*Stability is pairwise adjusted Rand index across 10 whole-sequence subsamples, measured on the same 100 anchor source sequences: 100 batch objects or 20,000 window objects. The window objects are repeated measures nested in those same 100 sequences, not 20,000 independent source sequences. These are descriptive resampling summaries, not significance tests.

In this run, heldout distortion decreased from k=1 through k=4 in all four settings. Larger k adds flexibility, but this observed decrease does not establish that a larger-k model is better. Silhouette, stability, and minimum cluster sizes vary by representation and scale. R/V silhouette is highest at k=3 at both scales; W1 is similar for batch k=2/3 and has higher window silhouette at k=2 than k=3. Stability patterns also differ. The run does not support one winning k or a single taxonomy shared across both representations and scales.

Full-TRAIN descriptive cluster shares (fraction of objects assigned, clusters sorted by ascending share):

| Scale | Representation | k | Cluster shares |
|---|---|---:|---|
| batch | W1 | 2 | 0.482, 0.518 |
| batch | W1 | 3 | 0.239, 0.322, 0.439 |
| batch | W1 | 4 | 0.155, 0.232, 0.281, 0.332 |
| window | W1 | 2 | 0.394, 0.606 |
| window | W1 | 3 | 0.271, 0.352, 0.377 |
| window | W1 | 4 | 0.177, 0.195, 0.236, 0.392 |
| batch | RV | 2 | 0.437, 0.563 |
| batch | RV | 3 | 0.243, 0.321, 0.435 |
| batch | RV | 4 | 0.211, 0.241, 0.269, 0.279 |
| window | RV | 2 | 0.385, 0.615 |
| window | RV | 3 | 0.250, 0.363, 0.387 |
| window | RV | 4 | 0.150, 0.248, 0.276, 0.325 |

### What the k=3 full-fit medoids look like

These are saved all-TRAIN medoids/profiles; cluster numbers are arbitrary. W1 medoids have central quantiles near 0.0253 for clusters 0/1 and 0.0380 for cluster 2. Tail coordinates distinguish them. For example, at the batch grid endpoints (q=.00781 and .99219), cluster 1 has `i0_dv0` values −2.069/+2.072 and `i1_dv0` −2.111/+2.062, so its batch medoid is not point-mass-like. At the 16-point window grid, cluster 1 is constant at 0.025322 across all eight channel profiles; that specific medoid is point-mass-like at the grid resolution. Batch cluster 0 has more distinct quantile coordinates in i0 than i1 channels (18–19 vs 8), while batch cluster 2 has more in i1 than i0 channels (25–27 vs 7). This is an empirical tail-profile distinction in raw `dv` values; it does not identify what generated it.

For R/V, the full-fit k=3 medoid coordinates are:

| Scale | Cluster | i0_R | i0_V | i1_R | i1_V |
|---|---:|---:|---:|---:|---:|
| Batch | 0 | 0.337 | 1.400 | 0.132 | 0.455 |
| Batch | 1 | 0.081 | 0.337 | 0.098 | 0.417 |
| Batch | 2 | 0.139 | 0.542 | 0.442 | 1.647 |
| Window | 0 | 0.020 | 0.056 | 0.030 | 0.079 |
| Window | 1 | 0.404 | 1.640 | 0.111 | 0.454 |
| Window | 2 | 0.152 | 0.535 | 0.525 | 2.032 |

At this scale, the saved medoids separate low update incidence/magnitude from profiles with larger i0 or i1 coordinates. These are coordinate summaries, not actor or market-state interpretations.

## Batch versus window scale

In the separate full-TRAIN descriptive fits at k=3, batch label versus modal 100-row window label ARI is 0.869 for W1 and 0.885 for R/V. Per-sequence window entropy averages 0.694 for W1 and 0.663 for R/V (median dominant-window share 0.715 and 0.730); only 6 W1 and 10 R/V sequences have zero entropy at k=3, so most are mixed. The scale comparison shows descriptive agreement alongside within-sequence mixtures. Agreement does not show that an entire sequence is homogeneous, and full-fit labels are not predictive validation.

Per-sequence compositions are in `window_composition_w1_k(2, 3, 4).csv` and `window_composition_rv_k(2, 3, 4).csv`. Cluster IDs are fit-specific empirical labels without intrinsic physical meaning.

## Interpretation and limits

- W1 asks whether objects share similar marginal raw-value distributions across eight `dv` channels. It does not capture ordering or joint behavior.
- R/V groups objects by update incidence and standardized update magnitude. The zero-activity mass is retained, not dropped or imputed. In full-scale windows, R=0 occurred in 476,174 i0 and 488,225 i1 block-windows. `V_active` is descriptive only.
- Full-batch clusters summarize a whole sequence and can conceal different windows inside it. Window labels describe 100-row objects, not detected change points or temporal regimes.
- Channel semantics are anonymous. Results support no claim about people, trading direction, true volatility, or predictive usefulness. No targets, stationarity diagnostics, null model, or external validation were used.
- Runtime: Python 3.12.2, NumPy 1.26.4, pandas 2.1.4, PyArrow 16.1.0, scikit-learn 1.6.1. pandas/PyArrow match the recorded H7 runtime but are below current root `pyproject.toml` minima. No packages were installed. The W1 pairwise training matrices peaked at 5,000×5,000 float64 (~200 MB) for windows and 1,000×1,000 (~8 MB) for batches; window-to-medoid assignment was chunked at 25,000 objects. The pre-run feature estimate was 1.43 GB with 228 GiB available; no memory or disk issue occurred.

## Artifacts

- Runner: `scripts/research/h8_dv_window_clustering.py`
- Config: `notebooks/configs/h8_dv_window_clustering.yaml`
- Summary, labels, profiles and figures: `data/outputs/H8_dv_window_clustering/full_train/`
- Notebook: `notebooks/experiments/H8_dv_window_clustering.ipynb`

**Checks:** source hash before/after matched; full summary marked complete; no test suite was run (only requested analysis/accounting diagnostics and output integrity checks).
