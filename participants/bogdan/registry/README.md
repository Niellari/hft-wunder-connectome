# Machine registry

`runs.jsonl` is the canonical participant record: one compact, independently
rescored completed run per line. `series.json` and `../RESULTS.md` are generated
views, never separate manually maintained score tables. `series_metadata.json`
contains only series labels, report links and interpretation limits.

The original twelve cross-team records remain unchanged in
[`research/experiment_registry/records.jsonl`](../../../research/experiment_registry/records.jsonl).
They are a compatibility registry, not substitutes for these individual runs.
