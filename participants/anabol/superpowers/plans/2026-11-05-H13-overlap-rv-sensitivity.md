# H13 — overlap sensitivity of R/V and W1 states

**Статус:** оба анализа выполнены; результаты опубликованы в отчёте и ноутбуке H13.

## Question and hypothesis

Does fitting the per-instrument `k=2` H12 R/V clusterer on densely overlapping length-100 windows change its heldout partition relative to fitting on non-overlapping length-100 windows, at the same nominal 5,000-window budget?

Compare `i0` and `i1` independently. The researcher and reviewer checked the initial R/V design; the user approved and the R/V comparison was executed. It tests a sampling-design change, not predictive utility or the physical meaning of clusters.

## Data and split

- Input: `notebooks/experiments/data1/train.parquet`; expected SHA-256 `4a7756449a4bcf272cf715bb405a2152987041605f6c1cce650243ab2abf4e81`.
- Each of 10,607 row groups contains 20,000 rows. Keep every rolling window inside its source row group.
- Use five whole-row-group folds from `int64(row_group_index) % 5`. Heldout size is 424,200 or 424,400 non-overlap windows per fold.
- The first H12 CV run cast row-group indices to `int8` before modulo. It misassigned 8,431 groups and mismatched the H8 fold-specific scales; those metrics were superseded by the corrected int64 rerun. H13 must use corrected folds and training-only transforms. H12 A→B and its contiguous-split rolling pass were unaffected.

## Paired training arms

For every fold, choose the same deterministic 100 training row groups for both arms, 50 training windows per group, and `k=2`:

1. **Non-overlap reference:** reproduce H12 sampling: 50 distinct windows from the 200 stride-100 windows in each selected group (5,000 objects total).
2. **Overlap arm:** choose one deterministic random run of 50 consecutive valid trailing endpoints per selected group. Consecutive length-100 windows share 99 of 100 rows (5,000 objects total). Use 0-indexed endpoints `t` from 99 through 19,999; run start is sampled so `t+49 <= 19,999`.

Use the correct fold-specific H7 RMS-increment scales for both arms. Fit R/V mean and standard deviation on the non-overlap reference’s 5,000-object training sample only, then apply that same transform to both arms and all heldout observations. Use the same k-medoids initialization seed, three restarts, and 30-iteration cap in both arms. No targets or score masks are read.

Equal object count does not mean equal independent information or row coverage: a run of 50 overlapping windows covers 149 distinct source rows per group; 50 non-overlapping windows cover up to 5,000. Report this as part of the sampling-design contrast.

## Heldout comparisons

Evaluate both fitted models on the same objects in each fold:

- **Primary:** all non-overlap windows from heldout row groups, matching H12’s object definition. Report ARI/NMI between the two models’ assignments, disagreement after label matching, per-model cluster shares, nearest-medoid distance, and silhouette on the same deterministic 1,000-object sample. Calculate silhouette for both sampling arms on both evaluation sets using the same points and distance geometry.
- **Rolling sensitivity:** from 100 deterministic heldout row groups, take one run of 10 consecutive trailing endpoints per group (1,000 objects). Report the same partition-agreement, occupancy, silhouette, and nearest-medoid measures; use the primary non-overlap evaluation to determine label matching and reuse that mapping here. Treat this highly dependent sample as descriptive.
- Summarize all five folds and their ranges; do not use IID confidence intervals. Fold order is not chronology.
- Include small scatter plots for each instrument showing identical rolling-test R/V points colored by each model, with both sets of medoids and their nearest-medoid boundaries.

## A→B transfer comparison

Repeat the H12 contiguous split: A = row groups 0–5302; B = 5303–10606. Construct indices as `int64` before any modulo operation. For each sampling arm and instrument, fit a 5,000-object model on A, then label the same full set of 1,060,800 non-overlap B windows. Separately fit the corresponding sampling arm on B and label those same B windows. Report ARI/NMI for A-model versus B-local labels in each arm; the B-local fit is an in-sample reference because its fit objects are included in evaluation.

Also compare A-overlap versus A-non-overlap assignments on the same B windows with ARI/NMI and label-aligned disagreement. This directly measures how the training sampling choice changes the transferred partition. Keep A/B RMS scales and R/V mean/std training-only, with a shared transform across the two arms within each half. Label A→B results as partition agreement, not independent accuracy or time validation.

## Inference transform

The R/V standardization is part of model geometry, not plot formatting. Persist each fitted model's per-channel RMS increment scales used to form V, R/V feature order, training means/stds, medoids, distance definition, and label convention. At prediction, form R/V with the saved RMS scales, apply the saved train means/stds unchanged, and assign to the nearest stored medoid. Never refit these values on the inference window or evaluation batch.

## Interpretation criteria

- High agreement plus similar cluster shares, heldout distances, and silhouettes suggests the partition is robust to this window-sampling choice at the fixed nominal budget.
- Lower agreement with stable internal metrics means the two sampling schemes induce different but geometrically viable partitions; it does not establish that either is more useful.
- A consistent internal-metric advantage for one arm indicates a better separated partition under the shared R/V geometry, not improved target prediction.
- A difference concentrated in rolling sensitivity suggests the model choice matters more for densely adjacent deployment windows.
- Different behavior for `i0` and `i1` is an instrument-specific result, not evidence of a physical mechanism.

No predictive target or PnL model is included.

## Exact marginal-W1 extension

The user approved a paired W1 comparison in the same H13 notebook. Both the non-overlap and overlap arms use exact empirical W1 on 100 raw `dv` values per channel: sort each of the four channels, calculate mean absolute sorted-value difference, divide by the corresponding train-only RMS increment scale, and average across channels. This is a marginal/channel-averaged metric, not a joint four-dimensional distribution distance; no row-order information is retained.

Reuse the H13 manifest, training/evaluation endpoints, corrected `int64(row_group_index) % 5` folds, and 5,000-object fit budget. Recompute channel scales using training groups only and share scales between paired arms. The exact calculation, W1 medoid curves, and W1 labels projected on the R/V plots are documented in the report and notebook.

## Files and execution

- Config: `notebooks/configs/h13_overlap_rv_sensitivity.yaml`
- Heavy R/V calculations: `scripts/research/h13_overlap_rv_sensitivity.py`
- Exact W1 calculations: `scripts/research/h13_overlap_w1_exact.py` with `notebooks/configs/h13_overlap_w1_exact.yaml`
- R/V plots with W1 class markers: `scripts/research/h13_w1_rv_overlay.py`
- Results notebook: `notebooks/experiments/H13_overlap_rv_sensitivity.ipynb`
- Report: `research/2026-11-05-H13-overlap-rv-sensitivity.md`
- Derived outputs, including model transform/medoid parameters: ignored `data/outputs/H13_overlap_rv_sensitivity/`

The R/V comparison and exact marginal-W1 extension were executed. Fold-level results, limitations, and links to the implementation are recorded in the research report. Neither analysis evaluates target prediction or PnL.
