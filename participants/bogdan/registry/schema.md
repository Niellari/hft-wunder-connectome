# `runs.jsonl` schema

Every line has a unique `experiment_id`, `series_id`, `variant`, `protocol_id`,
`split_id`, `status`, `baseline_id`, target-wise and Global WP `scores`, source
commit/path provenance, artifact availability and limitations. `delta_global_wp`
and `uncertainty` are nullable: absent evidence is not invented. Valid completed
statuses are `completed_verified` and `superseded`; the latter retains a real
finished provisional run without presenting it as the selected result.
