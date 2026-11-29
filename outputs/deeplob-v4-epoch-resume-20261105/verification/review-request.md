# Epoch continuation review

Read-only review of b696396 plus current working-tree scoped diff review.diff. No commits by this task.
Spec: docs/superpowers/specs/2026-11-05-epoch-optimizer-resume-design.md
Plan: docs/superpowers/plans/2026-11-05-epoch-optimizer-resume.md
Ledger: .superpowers/sdd/2026-11-05-epoch-optimizer-resume/progress.md

Evidence: baseline49; Task1 RED13fail→GREEN62; Task2 RED4fail→GREEN72 (211.05s). CPU parity exact for GRU and dropout+Python/NumPy random recipe. CUDA three directions passed, 17.39s. Registry43passed. Realv4 CUDA full20k-event trainbatch and separate20k validbatch: two separate epoch calls, AdamW79→158, both checkpoint and inference ZIPs isolated-check true. Smoke report outputs/deeplob-v4-epoch-resume-20261105/results.json. Ruff passes. Whole-suite currently running in full-tests.log, no outcome claimed yet.

Ignore concurrent model_registry/index.html and model_registry/models/deeplob-v3-smoke-20261105 changes; not part of this task. Review existing registry consumption compatibility via changed loader and test_model_registry.py.

Review Focus (from plan):
- Creating network/predictor consumes RNG: restoration before training neutralizes load constructor and respects completed validation.
- Best epoch differs from last: AdamW belongs to current; previous best survives continuation and deterioration.
- CUDA→CPU/CPU→CUDA: AdamW scalar step/device and explicit warning for unavailable CUDA RNG.
- Unused parameter may lack optimizer state; reject wrong order/shapes/nonfinite accumulators before update.
- Corruption must not downgrade to fresh AdamW; interrupted write must preserve previous checkpoint.

Return concrete important issues with file/line, reproduction reasoning; minor separate. Include every behavior considered but set aside (Declined to judge) with reason. No subagents and no file/index/HEAD mutations.
