# Bogdan — Alfa Connectome research

This participant-owned area contains completed HFT MICRO investigations and the
compact evidence needed to reproduce them. Shared dataset, metric and submission
contracts remain in [`src/hft`](../../src/hft); large local weights, predictions
and caches are intentionally not published.

## Current result

On the fixed local F2-B protocol, no Wave 1–4 causal/temporal proposal is a
confirmed improvement over the F2-B CatBoost reference (Global WP 0.364162).
The most useful established feature result is the move from the 128-sequence F2
baseline to the 512-sequence F2-B training design; its paired 95% interval is
[+0.025046, +0.085457]. These are local-dev results, not official scores.

## Directions

- [Baselines and descriptive analysis](experiments/00-baselines/README.md)
- [Feature engineering](experiments/01-feature-engineering/README.md)
- [Temporal representations](experiments/02-temporal-representations/README.md)
- Learned representations — no verified completed S06/L01–L03 series; active Wave 5 is deliberately absent.
- [Architecture comparisons](experiments/04-modeling/README.md)

## Important completed series

| Series | Research question | Protocol | Result | Conclusion | Details |
|---|---|---|---:|---|---|
| F2 scaling | Does training diversity/density matter? | feature-matrix dev32 | B 0.364162 | B improved over A; D-B inconclusive | [series](experiments/01-feature-engineering/f2-scaling-v1/README.md) |
| Wave 2 | Do event/structure features add causal value? | F2-B dev32 | control 0.370756 | Controls prevent a feature claim | [series](experiments/01-feature-engineering/wave2-v1/README.md) |
| Wave 4 | Do tested temporal representations beat F2-B? | F2-B dev32 | signature 0.364625 | No confirmed gain | [series](experiments/02-temporal-representations/wave4-v1/README.md) |

## Current work

Wave 5 is active in a separate worktree and is not a completed or published
result. Do not infer results from this repository area.

## Reproduce and inspect

Read the [workflow](docs/RESEARCH_WORKFLOW.md), [validation contract](docs/VALIDATION_CONTRACT.md),
[full generated results](RESULTS.md), and [machine registry](registry/README.md).
Use `uv run python participants/bogdan/scripts/run_experiment.py --series wave4-v1 -- --help`
to invoke a compatible historical runner after providing the documented local data.
