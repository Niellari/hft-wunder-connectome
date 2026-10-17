# Verified completed series
Values are grouped by `protocol_id`. Do **not** compare Global WP across protocols. Rows are generated from `registry/runs.jsonl` plus `registry/series_metadata.json`.
## f2-b-512x1024-dev32-seed42
| Experiment | Protocol | Baseline | Global WP | Delta | CI | Status | Report |
|---|---|---|---:|---:|---|---|---|
| Wave 1 event features | `f2-b-512x1024-dev32-seed42` | `hft-micro-f2-scaling-v1-b` | 0.370373 | see series | see report | 7 verified / 0 superseded | [wave1-v1](experiments/01-feature-engineering/wave1-v1/README.md) |
| Wave 2 structural/event controls | `f2-b-512x1024-dev32-seed42` | `hft-micro-f2-scaling-v1-b` | 0.370756 | see series | see report | 8 verified / 0 superseded | [wave2-v1](experiments/01-feature-engineering/wave2-v1/README.md) |
| Wave 3 temporal representations | `f2-b-512x1024-dev32-seed42` | `hft-micro-f2-scaling-v1-b` | 0.369344 | see series | see report | 12 verified / 0 superseded | [wave3-v1](experiments/02-temporal-representations/wave3-v1/README.md) |
| Wave 4 temporal controls | `f2-b-512x1024-dev32-seed42` | `hft-micro-f2-scaling-v1-b` | 0.364764 | see series | see report | 8 verified / 2 superseded | [wave4-v1](experiments/02-temporal-representations/wave4-v1/README.md) |

## feature-matrix-dev32-seed42
| Experiment | Protocol | Baseline | Global WP | Delta | CI | Status | Report |
|---|---|---|---:|---:|---|---|---|
| F2 decomposition | `feature-matrix-dev32-seed42` | `—` | 0.303173 | see series | see report | 3 verified / 0 superseded | [f2-decomposition-v1](experiments/01-feature-engineering/f2-decomposition-v1/README.md) |
| F2 scaling | `feature-matrix-dev32-seed42` | `—` | 0.368923 | see series | see report | 4 verified / 0 superseded | [f2-scaling-v1](experiments/01-feature-engineering/f2-scaling-v1/README.md) |
| Feature Matrix v2 | `feature-matrix-dev32-seed42` | `—` | 0.312812 | see series | see report | 10 verified / 0 superseded | [feature-matrix-v2](experiments/01-feature-engineering/feature-matrix-v2/README.md) |
