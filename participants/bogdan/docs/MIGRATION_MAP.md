# Migration map and compatibility boundary

| Published legacy path | Participant-owned canonical path | Reason retained |
|---|---|---|
| `research/hft_micro/*_REPORT.md`, `report_wave*.md` | `experiments/<direction>/<series>/README.md` | Old URLs contain detailed tables; new pages are canonical navigation. |
| `research/hft_micro/run_*.py` | `scripts/run_experiment.py --series …` | Historical runners use their original relative paths and artifact manifests. |
| `research/hft_micro/wave*_features.py` | `src/features.legacy_module()` | One implementation is retained; no duplicated feature math. |
| `research/hft_micro/VALIDATION_CONTRACT.md` | `docs/VALIDATION_CONTRACT.md` | Participant document summarizes scope and links to executable historical contract. |
| `research/experiment_registry/records.jsonl` | `registry/runs.jsonl` | The old 12 cross-team records remain compatible; new registry has actual individual HFT MICRO runs. |

The compatibility layer is intentional until all historical consumers are known.
New participant experiments must use this directory, not add new material to
`research/hft_micro`.
