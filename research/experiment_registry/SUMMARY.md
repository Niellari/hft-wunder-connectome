# Alfa Connectome experiment registry

Initial revision date: 2026-10-14. The registry covers all five published
remote branches and PR refs 1–7 available through the authenticated Git remote.
PRs 1–6 are merged by main-history evidence; PR 7 is open by its live merge ref.
The unauthenticated GitHub REST endpoint returned 404, so this state is recorded
as Git-ref inference rather than asserted API metadata.

Latest incremental check: 2026-10-16. It added published branches `anabol` and
`feat/gru-validation-checkpoints` plus PR #8 to the manifest. The former supplied
the H0 record below; the latter documents core checkpoint validation rather than a
new measured model-quality result. No candidate required manual review.

## Comparable local selection results

All HFT MICRO scores below are author-published local results on the same
`train-v1` protocol: 256 independent train sequences, deterministic fixed 64
sequence selection subset, seed 20261015, 1,273,664 post-warm-up rows, exact
global weighted Pearson, and no protected holdout read. They are not official
validation or leaderboard scores; saved weights and predictions are ignored local
artifacts and were not retrievable in this revision.

| Experiment | Representation | WP t0 | WP t1 | Global WP | Finding |
| --- | --- | ---: | ---: | ---: | --- |
| `hft-micro-linear-current-all-v1` | Linear, current raw 112 | 0.25665 | 0.23145 | **0.24405** | Best published preliminary control. |
| `hft-micro-mlp-current-all-v1` | 24-unit MLP, current raw 112 | 0.23728 | 0.23230 | 0.23479 | Did not exceed linear control. |
| `hft-micro-linear-temporal-all-v1` | Linear, 1456 causal temporal features | 0.22356 | 0.13500 | 0.17928 | Broad history expansion lost materially. |
| `hft-micro-linear-temporal-i0-only-v1` | Linear, 780 i0/additional temporal | 0.13469 | 0.12769 | 0.13119 | i1 helps within this weaker temporal design. |
| `hft-micro-structure-updates-v1` | Raw + causal deltas/masks | 0.25484 | 0.21719 | 0.23601 | Negative fixed ablation. |
| `hft-micro-structure-residual-v1` | Raw + residual deltas | 0.25369 | 0.21565 | 0.23467 | Negative fixed ablation. |
| `hft-micro-structure-graph-v1` | Raw + graph aggregates | 0.25318 | 0.20714 | 0.23016 | Negative and slower fixed ablation. |

## Other evidence

- The train-only EDA finds high within-sequence target persistence and strong
  target anti-association, but explicitly does not establish causal predictive
  value. Treat its feature correlations only as hypotheses.
- Nikita's GRU v2 short run reports Global WP 0.518431 (t0 0.545537, t1
  0.491325), but it uses one train and one validation sequence / 2,599 scored
  rows. It is a pipeline smoke-test, not comparable with HFT MICRO selection.
- The ONNX baseline's 0.484461 score is also single-sequence notebook evidence
  without a fixed split. It must not be ranked against the table.
- No published official-mask evaluation, protected-holdout result, or retrievable
  trained weight/prediction artifact was found in the scanned Git history.
- The later H0 batch-profile study (`anabol-h0-batch-profiles-20261013`) is a
  separate descriptive result: no overall neighbor effect was found, and its
  apparent two-cluster geometry is dominated by row group 6058. It is not a
  validation or model-quality result.

## Incremental use

Run `build_index.py` after changing `records.jsonl`. For a later GitHub check,
run `check_github_changes.py --manifest github_state.json --new-manifest <path>
--report <path>`. It compares only new branch heads to this manifest and emits
changed files, commits, and paths that merit ML-result review; it does not start
monitoring or alter repository source.
