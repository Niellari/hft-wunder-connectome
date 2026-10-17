# Experiment registry schema

`records.jsonl` is append-only and one `experiment_id` denotes one result.
Existing required fields are `author`, `source`, `model`, `features`,
`protocol`, `scores`, `artifacts`, `status`, `conclusion`, and `limitations`.
New records may additionally carry `family`, `variant`, `protocol_id`,
`dataset_split_id`, `baseline_experiment_id`, `metrics`, `delta_vs_baseline`,
`controls`, `confidence_interval`, `source_branch`, `source_commit`,
`code_path`, `report_path`, `artifact_manifest`, and `evidence_level`.

Unknown measurements are null, never inferred. Artifact availability is stated
as Git-published, verified external, local-only, missing or unknown.
