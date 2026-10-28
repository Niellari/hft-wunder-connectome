# H2 Row-Time Structure Plan

**Frozen prior:** 2026-10-26 11:17:35 UTC. This table was written before opening any H2 output and before computing any new TRAIN statistics. Existing H0 baseline below is prior knowledge, not a new measurement. The approved H2 census starts only after this file exists.

**Goal:** describe within-batch row transitions and assess indirect evidence about clock-time snapshots, event-indexed/filtered rows, mixed/other mechanisms, and unresolved cadence. These hypotheses need not be mutually exclusive. No timestamps, physical cadence, raw-data reconstruction, model fitting, validation, or causal claims.

**Approval:** user-approved bounded H2 package with Reviewer PASS, relayed by the coordinating agent. Execution stays in `participants/anabol/`; no commit/push. Existing dirty work is preserved. Researcher → analyst role handoff is explicitly authorized for this patch.

## Sources and known baseline

- [Data overview](https://wundernn.io/connectome/docs/data_overview): one moment for i0/i1, 112 float32 features, a batch (`seq_ix`) has 20,000 ordered rows; batches independent and ids shuffled. Cadence is not specified. `dp/dv` are trade price/volume features; their updates need not be individual transactions. p/v indices identify components rather than ordered depth.
- [FAQ](https://wundernn.io/connectome/docs/faq): features anonymized. Official documentation checked on 2026-10-26 through indexed full page text after direct opening returned no readable body.
- Known prior H0 all-TRAIN pooled baseline only: about 0.37% adjacent pairs show no changes in all 104 p/v/dp/dv fields while at least one a changes; about 99.63% change some market field. Audit existing H0 cells after freezing this table to extend rather than repeat that result. A prior `dp/dv trigger` means a feature update, not an executed trade.

## A priori interpretation table

Directions below concern mechanisms under explicit assumptions; no numerical cutoff is chosen after seeing the census. A long/short run is descriptive relative to the observed within-batch distributions, not a clock interval. Co-update means updates on the same row transition, not simultaneous raw events.

| ID | If observed | Strengthens / weakens | Expected confounders | Permissible conclusion |
|---|---|---|---|---|
| P1 | Many all-market unchanged transitions and stable runs across both instruments | Supports clock snapshots with carry-forward; weakens a strict filter requiring some visible market field to change on every retained row | Event rows caused by hidden/a features; rounded or stale visible representations; filtering before feature transforms | Redundant visible market states exist; clock-time remains one compatible mechanism |
| P2 | Almost every transition changes some market family, but individual families/instruments often remain stable | Supports event-indexed or visible-update filtering relative to a slow clock with long carry-forward; weakens neither a sufficiently fine clock nor mixed sampling by itself | High event intensity; dense rolling/normalized features; multi-instrument union stream; omission of quiet periods | Update-dense retained rows, without identifying the time grid |
| P3 | One instrument often updates while the other remains completely stable; asymmetric co-update tables repeat across batches | Supports asynchronous/event-union/carry-forward mechanisms; weakens a model of always joint refresh | Clock snapshots of asynchronous feeds; unequal activity or stale feed; common feature preprocessing | Instrument update asynchrony; no proof of event indexing |
| P4 | Both instruments and many families update together on nearly every transition | Supports joint refresh, clock resampling, or shared dense transformation; weakens a simple one-event-one-local-family story | Coalesced events; busy markets; normalization; shared reference variables | Joint feature updates; event aggregation and clock snapshots remain indistinguishable |
| P5 | Long family stable runs and dispersed row-count gaps between changes, with strong batch heterogeneity | Supports carry-forward/asynchronous updates and variable row-count activity; weakens constant update-per-row assumptions | Variable market activity on a regular clock; rolling windows; quantization; constant/broken components | Family age/activity can be expressed in row counts; these are not elapsed times |
| P6 | Family changes have unusually concentrated/repeated integer gaps or step-position patterns | Supports deterministic cadence in the representation, refresh windows, or filtering; does not distinguish clock time from row-index algorithms | Scheduled features, rolling buffers, warm-up/edge effects, aliasing, preprocessing | Row-position structure only; no milliseconds/seconds inferred |
| P7 | `dp/dv` changes are sparse/dense or co-update with p/v in characteristic patterns | Supports selective/dense trade-feature refresh respectively; does not directly count transactions or identify sampling | History buffers, aggregation, transformed prices/volumes, carry-forward, repeated identical trades | Characterize trade-related feature updates only |
| P8 | a fields vary with `step_in_seq`, or update when all market fields remain unchanged | Supports an additional row-generating/transforming mechanism; weakens the claim every retained row is triggered only by a visible market change | Anonymized state/normalization, hidden events, batch construction, smooth transforms | Exploratory numeric associations without semantic naming, p-values, or clock reconstruction |
| P9 | Pooled patterns differ materially from equal-batch summaries or have broad batch quantiles | Supports heterogeneous/mixed mechanisms; weakens a single universal sampling story | Denominator/missingness differences, regimes, instrument inactivity, transformed representations | Describe heterogeneity and weighting; do not infer temporal ordering between batches |
| P10 | Patterns fit several hypotheses equally well, or nonfinite/constant cases dominate relevant summaries | Supports unresolved/mixed/other; weakens confident mechanism selection | Identifiability limits; missing timestamps/contract; feature transforms and censoring | Declare non-discriminating evidence; no exact cadence claim |

## Approved census and definitions

- Read TRAIN only through `ANABOL_TRAIN_PATH` or the existing repository-relative dataset; never save a machine path. No VALID/test, targets, prediction masks, external data, or source-data copies.
- Full TRAIN census, streaming one Parquet row group (one batch) at a time. Validate 20,000 rows, one `seq_ix`, steps 0..19,999, unique ids, stored float32 fields, expected feature schema. Never compare across batch boundaries. All 19,999 internal transitions retained, including warm-up.
- Compare stored float32 bit patterns, including signed zero. A per-feature transition is known only when both values finite; nonfinite transitions are unknown, counted separately, and excluded from that feature's change rate.
- Groups: p/v/dp/dv separately for i0/i1; each a0..a7 separately; combined i0-market, i1-market, all-market, all-a only as named aggregates. Family changed if any comparable feature changes; unchanged only if every feature is comparable and finite; unknown otherwise. Unknown family states excluded from its change rate and from four-way tables, and break stable runs/gaps. Count feature-level unknowns and family-level unknowns separately, including partially unknown families with a known change.
- For each batch/group: changed/unchanged/unknown counts and comparable rate; stable run lengths (consecutive unchanged transitions, measured in transition counts; boundary-censored, no invented preceding state); gaps between change-transition indices within finite-known segments (row steps; first/last incomplete intervals censored). Store histogram sufficient counts plus per-batch summaries, not raw rows.
- Cross-instrument four-way counts (`neither`, `i0 only`, `i1 only`, `both`) for matching p/v/dp/dv families and all-market; unknown joint transitions reported separately. No transaction interpretation.
- Exploratory a diagnostics: within-batch Pearson(a, step_in_seq), finite-only and constant values undefined; a changed rates conditional on all-market unchanged versus changed; numeric summaries of a on no-market-change transitions, without semantic names or p-values. Summarize correlations per batch, do not pool them as independent rows.
- Pooled counts/rates and equal-batch mean/median/quantiles explicitly separated. Effective descriptive replication unit is the batch; 212m pairs are not treated as independent evidence. No p-values, confidence claims, significance tests, or parameter search.

## Files and execution

- [x] Freeze this prior plan/table before any new scan.
- [x] Audit H0 relevant source/output cells and reuse the established baseline (no rescan).
- [ ] When valid TRAIN is available, implement one bounded-memory script `scripts/research/h2_row_structure.py` with necessary runtime accounting invariants; no test files or suite.
- [ ] Store parameters in `notebooks/configs/h2_row_structure.yaml`; reuse installed libraries/uv when available, no dependency changes. Output under ignored `data/outputs/H2_row_structure/` inside anabol.
- [ ] Run full TRAIN census after checks; record prior SHA256, timestamps, input metadata excluding machine paths, code hashes, runtime and software versions.
- [ ] Create concise `notebooks/experiments/H2_row_structure.ipynb` calling the script or reading aggregates, with actual embedded visualizations and final `## Вывод`.
- [ ] Add `research/2026-10-26-H2-row-structure.md`: compare each P1..P10 expected pattern to the observed values and give bounded supports/weakens/non-discriminating verdicts plus confounders. Candidate model handoff only: causal row-count activity, feature age and co-update signals for later authorized additions/ablations; not tested now.
- [ ] Update README/CHANGELOG navigation; verify relevant code/config/output invariants, notebook outputs and path hygiene. No broad repo suite, commit or push.

## Scope and checks

Only new H2 script/test/config/notebook/report and targeted README/CHANGELOG additions are in scope. Existing H0/H1, other participants, common data/config/core and canonical role instructions remain unchanged. No existing caller/interface changes required. Checksum existing dirty files before/after when practical; newly generated aggregate artifacts ignored by Git. If Desktop write is unavailable, stop before a scan or partial experiment; do not relocate data.

## Execution addendum

Before implementation, the coordinating agent relayed the user's adjustment: no separate test files or test suite. Use necessary runtime accounting assertions/invariants in the census and relevant diff/format checks. This supersedes the test-file item above; P1–P10 are unchanged. Initial frozen-file SHA256: `be6241edf8fa5f5584ba15d6dbd60d148cdceb643e39bf50a371d66e4ecedf82`.

The existing local TRAIN copy was located inside `notebooks/experiments/data/`; it is read in place via a process-local `ANABOL_TRAIN_PATH`. Available installed Anaconda Python has PyArrow/NumPy/Matplotlib/PyYAML; uv and OmegaConf are unavailable. Reuse this runtime without installation or shared dependency changes, as in H0. Record exact versions and the environment limitation with the results.


## Execution status: BLOCKED

2026-10-26: the only existing TRAIN found in the known Desktop/Downloads project/starterpack directories is the local copy inside `notebooks/experiments/data/`. Its size matches the historical H0 metadata (29,240,219,011 bytes), but construction of `pyarrow.parquet.ParquetFile` fails with `ArrowInvalid: Parquet magic bytes not found in footer`. A read-only footer check failed; the immediately following scanner launch also failed at the same constructor before any row-group read. There were no further attempts on this file.

**Observed sample: 0 TRAIN batches, 0 rows, 0 adjacent transitions.** The census never started; no H2 measurement, aggregate summary or visualization exists. No VALID/test/targets were read, no repair/copy/download or dependency installation occurred. Searches in the known Desktop/Downloads folders found no alternative original TRAIN. The failed scanner/config scaffold was removed; only this prior plan, a blocked notebook, a status report and local status metadata are retained. The existing source file was never changed. P1–P10 remain unchanged; comparisons to new observations cannot be made.

Next required input: an intact existing TRAIN Parquet file supplied through `ANABOL_TRAIN_PATH`. File size alone is not integrity evidence. Resume this approved census only after its footer and batch contract can be read; do not infer cadence or promote the old H0 baseline to an H2 result.
