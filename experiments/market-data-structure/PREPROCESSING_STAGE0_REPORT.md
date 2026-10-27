# HFT MICRO: Preprocessing Research Stage 0

## Scope and provenance

Stage 0 created research infrastructure and ran G01--G03 only.  It did not
train CatBoost, MLP, or GRU and did not start any experimental wave.  All
diagnostics use 32 deterministic independent sequences from the train role
(640,000 rows, 20,000 per sequence).  The fixed 32-sequence dev partition and
the protected holdout were not read.  The source catalogue is copied verbatim
to `hft_connectome_preprocessing_research_v1.md`; the generated registry has
29 distinct IDs and preserves each original formulation.

The future baseline protocol is fixed in the wave manifest: CatBoost GPU + F2,
scaling configuration B (512 x 1,024), seed 42, original 32-sequence dev, and
the saved Global WP 0.364162.  A deterministic reserve of 128 train-role
sequence IDs was made after excluding prior matrix/scaling training IDs, dev
IDs, and the earlier 64 independent-check IDs.  The reserve is recorded only;
it was not read during Stage 0.

## G01: Anonymous Geometry

Price-like groups have extremely stable within-group observed ordering by this
diagnostic: median pair-order stability is 1.000 for all four bid/ask price
sets, while rank-change shares range from 0.0052 to 0.0214.  This is a
statistical property of the anonymous representation, **not** confirmation
that the column indices are physical book depths or that price values share
market units.

Volume-like columns are not nonnegative: negative shares are 0.389--0.641
across the four groups and zero shares are effectively zero.  Consequently,
physical-size concentration, entropy, depletion, or gap claims are not
admissible without a signed/robust-rank reformulation.  The observed volume
rank-change shares (0.0975--0.1809) are far less stable than the price-like
rank ordering.

Price/volume update-indicator matching is weak or unstable in three sides:

| Side | Mean best absolute update correlation | Matching stability | G01 pair-feature eligibility |
| --- | ---: | ---: | --- |
| i0 bid | 0.1374 | 0.0625 | No |
| i0 ask | 0.0826 | 0.1250 | No |
| i1 bid | 0.3694 | 0.2188 | No |
| i1 ask | 0.3729 | 0.7812 | Locally passes diagnostic threshold |

One locally passing statistical group is insufficient to establish a common
price-volume correspondence.  S03 must remain gated; no paired interaction or
true microprice/OFI construction is licensed by G01.

## G02: Update Semantics

No row in this sample has all 112 components unchanged.  The number of changed
components per transition has quantiles: p10=18, p50=38, p90=70, p99=103.
Observed updates are therefore multi-column representation events rather than
isolated scalar moves.  Selected group update shares are 0.210 (i0 prices),
0.667--0.696 (i0 volumes), 0.088 (i1 prices), 0.369--0.377 (i1 volumes), and
0.259--0.325 (trade-like groups).  The `a*` group changes in essentially every
transition.

This establishes only co-update structure.  It does not tell whether rows are
snapshots, aggregate events, new orders, cancellations, or signed trades.  E01
may be named observed change-flow proxy; E02/E05 can operate on update events;
E03/E04/E06 require their explicitly nonphysical proxy terminology.

## G03: Effective History

For eight aggregate channels, causal old-window average changes were
residualized against 1/4/16/64-step aggregate changes.  The table shows the
mean absolute partial association with the two train-role targets; the placebo
permutes only the older causal summary within each sequence before the same
calculation.  These are diagnostic associations, not model scores.

| Past window (steps) | Real mean abs partial association | Real maximum | Placebo mean abs |
| ---: | ---: | ---: | ---: |
| 32 | 0.014653 | 0.070086 | 0.004755 |
| 128 | 0.018131 | 0.078743 | 0.004367 |
| 512 | 0.023973 | 0.103579 | 0.004379 |
| 2,048 | 0.026003 | 0.088365 | 0.004394 |

The association above placebo is consistent with possible information beyond
near changes in this diagnostic sample, with no claim about elapsed physical
time or forecast utility.  It keeps T01 and long-memory candidates eligible,
but does not choose a horizon or justify a new feature family by itself.

## Implementation Contracts

`implementation_contracts.json` has all mandatory fields for all 29 IDs:
inputs, transformation, parameters, causal state/reset, train-only fit,
output schema, control, unit tests, source/deviation, and material alternatives.
The original catalogue deliberately leaves several materially different
implementations open (for example PCA vs robust/sparse PCA, CUSUM vs
Page-Hinkley, and hard vs soft matching).  Per the added requirement, every
hypothesis is currently marked `NEEDS_SPECIFICATION`; no arbitrary candidate
has been promoted to an experiment.

Ready common infrastructure is separate from hypothesis approval:

- `preprocessing_framework.py` defines sequence-local module fit/transform
  contracts and `causal_prefix_check` / `sequence_reset_check`.
- `test_preprocessing_framework.py` passes the causal prefix and reset test.
- `run_preprocessing_stage0.py` deterministically rebuilds registry, reserve
  manifest, wave manifest, G01--G03, and append-only planned states.
- `build_preprocessing_contracts.py` requires exact ID parity with the 29-item
  registry and materializes the explicit blocked contracts.

No individual S/E/T/X/L hypothesis is implementation-ready until its listed
alternatives, dimensions, initial parameters, and control are approved.  This
is intentional: the source document is a catalogue of hypotheses, not an
algorithmic specification or evidence of Connectome performance.

## Artifacts and Next Decision

Generated files outside Git:

- `outputs/hft_micro/preprocessing_stage0_v1/hypothesis_registry.json`
- `outputs/hft_micro/preprocessing_stage0_v1/implementation_contracts.json`
- `outputs/hft_micro/preprocessing_stage0_v1/stage0_manifest.json`
- `outputs/hft_micro/preprocessing_stage0_v1/wave_manifest.json`
- `outputs/hft_micro/preprocessing_stage0_v1/diagnostics.json`
- `outputs/hft_micro/preprocessing_stage0_v1/registry_states.jsonl`

The next work is a research decision, not an automatic run: approve a precise
contract for a small predeclared wave subset, including its parameters and
controls, then separately authorize the corresponding training series.  The
reserved 128 sequences remain untouched for one future confirmation only.
