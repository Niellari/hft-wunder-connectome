# Research workflow

1. Work in an isolated participant/topic branch and identify a series/protocol.
2. Use `src/hft` for shared contracts; put participant-only additions here.
3. Save compact metrics, config/provenance and ignored local predictions/weights.
4. Independently rescore saved predictions before calling a run verified.
5. Import or append one record per completed run, then run
   `uv run python participants/bogdan/scripts/validate_results.py`.
6. Write/update the single series report. Do not create one Markdown page per run.
7. Use `publish_completed.py --series <id> --dry-run`, review the scoped Git diff,
   commit only that series, then use `--apply` on the authorized branch.

Publication occurs after a completed series, never automatically for active work.
