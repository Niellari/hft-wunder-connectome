# `runs.jsonl` schema

Every line has a unique `experiment_id`, `series_id`, `variant`, `protocol_id`,
`split_id`, `status`, `baseline_id`, Global WP `scores`, source commit/path
provenance, artifact availability and limitations. `t0_wp` and `t1_wp` are
recorded when restored from a verified metric artifact; they may be `null` when
the published independent closure retained only Global WP. `delta_global_wp`,
`uncertainty`, `control`, `what_tested`, `conclusion`, and `result_status` are
optional evidence fields. Absence is shown rather than invented. Valid completed
statuses are `completed_verified` and `superseded`; the latter retains a real
finished provisional run without presenting it as the selected result.
