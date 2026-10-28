# H3: Trade Feature Semantics

**Status:** design reviewed; execution not approved. This prior is fixed before any new H3 data scan.

## Question and limits

Can the observed behavior of `dp` and `dv` features support cautious, physically interpretable candidate roles for later model testing? The scope is all 16 trade-related columns: four `dp` and four `dv` fields for each of `i0` and `i1`, plus same-instrument `p`/`v` fields as comparison families. TRAIN only; all sequences. Do not use targets, VALID/test, or models in this diagnostic.

Connectome describes `dp`/`dv` as trade-price/trade-volume features and mentions trade history, but does not document index mapping, units, formulas, signs, or horizons. No result here can identify raw transactions, buy/sell side, exact channel order, tick size, elapsed time, or physical units. An update is a stored-feature change, not proof of a trade. Literature motivates candidate mechanisms only; its market-specific parameters do not transfer directly.

## Frozen prior table

The hypotheses can coexist. H2 update rates are prior context, not trade frequencies: pooled feature-group rates were `i0_dp` 32.07%, `i0_dv` 17.67%, `i1_dp` 23.60%, and `i1_dv` 26.65%.

| Hypothesis | If observed | Supports / weakens | Confounders and allowed conclusion |
|---|---|---|---|
| Price-like `dp` representation | Within-sequence `dp` values have stable rank association with the same instrument's `p` family across many sequences | Stable association supports compatibility with a shared price-related component; absent or highly variable association weakens a simple common-price representation | Shared transforms, normalization, and dependencies can create the relation. Do not infer common units, best quote, or identity with a `p` field. |
| Size-like `dv` representation | `dv` distributions are nonnegative or show a consistent magnitude pattern, with stable association to the same instrument's `v` family | Supports compatibility with size/volume-like values; signed or centered patterns support a transformed/imbalance-like representation instead | Sign, zeros, tails, and association do not identify execution size, side, units, or whether values are levels versus changes. |
| Retained history or parallel channels | The four same-family fields show repeat/update and co-update patterns that differ reproducibly across sequences | Long stable runs and staggered updates support retained information; distinct stable profiles support heterogeneous channels. Similar profiles support possible redundancy | Repeated market values, rounding, carry-forward, and transforms can mimic channel history. Do not assign recency, order, venue, or category to indices. |
| Multi-scale or transformed representation | Fields differ reproducibly in dispersion, update runs, and dependence on other fields | Stable differences support different effective smoothness or representation roles; uniform behavior weakens differentiated-channel explanations | These are row-index properties, not elapsed-time horizons. Scaling and preprocessing can produce the same pattern. |
| Trade/book coupling and redundancy | Within-sequence associations among `dp`/`dv` fields and their same-instrument `p`/`v` families are stable across sequences | Strong stable association supports shared observed structure; low association supports distinct observed variation, not predictive value | Correlation is descriptive and may reflect common construction. It does not establish causal price impact or feature usefulness; those require later model ablation. |
| Discrete or repeated encoding | Values show concentrated zero mass, ties, or apparent step patterns across sequences | Supports a quantized or repeated stored representation | Float32 representation, anonymization, rounding, and repeated economic values confound this. Never call a step a market tick. |

## Bounded diagnostic package

After explicit user approval, run one TRAIN-only streaming pass over all full sequences (expected 10,607 sequences of 20,000 rows). Process one sequence at a time; retain only its selected 16 trade and 88 comparison `p`/`v` columns, then discard it. Validate schema, sequence length, and aggregate accounting. Save aggregate summaries only, never raw rows.

Per trade field and sequence, compute finite/unknown counts, zero/negative/positive shares, distinct-value share, fixed quantiles (1/5/25/50/75/95/99%), update share, and stable-run q50/q95/max lengths in row transitions. Update definition must exactly match H2: compare stored float32 values bitwise only when both adjacent values are finite; otherwise mark the transition unknown, exclude it from the update denominator, and report eligible/unknown pair counts. Unknown transitions break runs.

For each trade field, calculate within-sequence Spearman correlations against all 22 same-instrument comparison fields (`dp` vs `p`, `dv` vs `v`); reduce the 22 absolute correlations to their median and report how many were defined. Also calculate the 28 within-instrument pairwise Spearman correlations among its eight trade fields (6 `dp`–`dp`, 6 `dv`–`dv`, 16 `dp`–`dv`). Use average ranks for ties. If either field is constant or otherwise has zero variance, mark the correlation undefined; do not replace it with zero.

Summarize every per-sequence measure with equal-batch median and q05/q95, plus defined sequence count/total. Show pooled counts only for basic rates; do not treat rows as independent or use row-level p-values. No post-hoc thresholds: interpret direction and stability descriptively, with uncertain or mixed patterns reported as unresolved.

Outputs for the approved run: one ignored aggregate bundle under `data/outputs/H3_dp_dv_semantics/`; one compact notebook with (1) sign/zero/update summaries, (2) feature-wise batch distributions/runs, (3) `dp`–`p` and `dv`–`v` association summaries, (4) within-instrument trade-field association heatmaps; and one result report that compares observations to this frozen table. Heavy computation stays in one research script.

## Review, decision, and next scope

The reviewer accepted this design after the update-share definition was aligned with H2. Review did not verify the hypothesis or authorize a run. No TRAIN scan, H3 calculation, model, or target analysis has been performed.

A later, separate model study may test whether interpretable feature groups add predictive value. Its design and method are not specified here; model usefulness will not be inferred from this descriptive diagnostic.

## Research basis

The official Connectome [data overview](https://wundernn.io/connectome/docs/data_overview) is the source for the documented feature families; exact component semantics remain unavailable. Cont, Kukanov, and Stoikov find that short-interval price changes relate more robustly to order-flow imbalance than to trade volume alone, motivating caution about treating `dv` as a direct price-pressure measure ([paper](https://arxiv.org/abs/1011.6402)).
