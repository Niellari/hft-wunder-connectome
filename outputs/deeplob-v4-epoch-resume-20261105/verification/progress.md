# SDD ledger — plan: docs/superpowers/plans/2026-11-05-epoch-optimizer-resume.md

Base: b696396. Native execution approved; existing checkout AK_research retained per user preference.
Pre-flight Tasks 1→2: save_model resume_payload, TrainingState version/mode, PyTorchModel._resume_payload agree.
Pre-flight Tasks 2→3: fit and load_model stay public entry points; deployment loader must read format 4.
Ruling: skill helper scripts lack executable bits; invoke workspace via bash and maintain equivalent task briefs/test logs/ledger directly, without modifying skill installation.
Ruling: no commits in implementation per approved plan; task ranges include working-tree diff.
Task 1: in progress.
Task 1: complete (working tree; RED 13 failed/13 passed; GREEN 62 passed in 11.65s; baseline 49 passed).
Task 2: in progress.
Ruling: AdamW validation accepts the shared loop single-group defaults plus configured lr/weight_decay; arbitrary external optimizer recipes remain outside the contract.
Ruling: concurrent model_registry/index.html update and new registry entry observed during Task 2; leave untouched and exclude from this task/review scope.
Task 2: complete (working tree; RED 4 failed; GREEN 72 passed in 211.05s). Exact uninterrupted/split parity passed for GRU and dropout+Python/NumPy RNG recipe; old checkpoints warn and continue.
Task 3: in progress.
Ruling: CUDA tests characterize the shared capture/restore paths introduced under Task 1/2 RED-GREEN, rather than adding an independent training algorithm.
Task 3 evidence: CUDA 3 passed (17.39s), registry 43 passed (43.01s), real v4 20k-batch smoke resumed 79→158 AdamW steps and two isolated ZIP exports passed.
Ruling: run the one read-only whole-change review concurrently with final full-suite verification after code/docs/smoke completion; acceptance remains gated on green final tests and addressed findings. Avoids idle serial time, no shared mutation by reviewer.
Final review: important empty-AdamW-state acceptance reproduced; fix required before completion. Minor CUDA one-byte RNG acceptance reproduced against actual CUDA Generator (legal sizes 8/16, illegal 1/24). One fix pass will cover both with RED→GREEN.
Final: Ruling: keep unused individual parameter states legal, reject wholly empty optimizer state for epoch restoration; an epoch claiming updates must carry accumulated state.
Final: Ruling: intermediate exact resume, external optimizer groups/options, device/library bitwise parity, MPS and competition runtime/quality remain outside agreed scope; old mini checkpoints fresh mode and CPU/CUDA behavior are explicit. Concurrent registry data remain untouched. Full-suite success is an executor gate, not assumed from review.
Review fix pass: 4 regression failures reproduced (empty AdamW + malformed CUDA bytes at save and load); fixed validation, 5 focused tests passed (3.25s), including still-allowed unused parameter. CUDA legal generator encodings 8/16 bytes verified empirically. Local CUDA validation preserves global CUDA RNG. CUDA3 passed again (13.54s).
Pre-fix full suite: 339 passed, 3 skipped, 188 warnings (405.39s).
Ruling: final full suite after validation fixes runs as two disjoint file shards using the same uv CPU environment, 1 CPU thread each, separate temp/cache directories. Union of all rg-discovered test_*.py files checked; no dependencies changed. This reduces wall time without omitting tests; final result remains gated on both exit codes.
Task 3: complete (working tree; final whole suite two disjoint shards: 343 passed, 3 skipped; collection 346 matches. CUDA3 passed separately; repeated real v4 resume/export passed; Ruff/format/diff check passed).
Final review: one independent reviewer; important empty-state hole and minor CUDA-length finding reproduced and fixed with regression tests; no outstanding findings.
