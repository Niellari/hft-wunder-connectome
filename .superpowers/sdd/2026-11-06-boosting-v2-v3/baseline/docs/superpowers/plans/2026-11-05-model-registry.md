# Model registry implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox syntax for tracking.

**Goal:** Register exact trained artifacts and evaluation history in Git, with an offline HTML dashboard and a team skill.

**Architecture:** Extend artifact persistence in `models/artifacts.py`; extend CLI/report adapters in `scripts/workflows.py`. Generate a self-contained dashboard from a checked-in template. Keep each artifact's existing metadata and add a registry namespace.

**Tech Stack:** Python 3.11+, existing PyTorch/Hydra/OmegaConf, standard library, HTML/CSS/JavaScript, pytest/ruff through uv.

**Spec:** `docs/superpowers/specs/2026-11-05-model-registry-design.md`.

## Global constraints

- Reuse `AK_research`, as requested; retain all existing DeepLOB changes.
- Ordinary Git, no LFS; each binary must be smaller than 100 MiB.
- No new Python core modules; develop existing responsibilities per PROCESS-03.
- Existing artifacts and commands stay compatible; no new dependencies.
- Unknown values stay null; user-reported results remain attributed.
- No fabricated experiments or automatic registration of local weights.
- Execute inline following the user's instruction to proceed. Commit is unavailable until Git author identity is configured; do not invent it.

## Review focus

1. Wrong weights or metadata must fail validation before a result is published.
2. Replayed commands must not duplicate evaluations; corrections preserve history.
3. User-controlled strings must not execute in HTML or escape registry paths.
4. Protocol/environment/timing differences must prevent misleading comparisons.
5. Partial test-system results and missing ZIP must remain useful and explicit.

## Task 1: Artifact registry

**Files:** Modify `src/hft/models/artifacts.py`; create `tests/test_model_registry.py`.

**Interfaces:** `register_model(root: Path, source: Path, *, instance_id: str, model_ref: str, author: str, evaluation: dict, label: str | None = None, training_commit: str | None = None) -> dict`; `read_registry(root: Path) -> list[dict]`; `record_evaluation(root: Path, instance_id: str, evaluation: dict, *, mode: str = "add", reason: str | None = None) -> dict`; `attach_submission(root: Path, instance_id: str, source: Path, *, submission_id: str, author: str) -> dict`.

- [x] Write tests for real tiny GRU/DeepLOB artifact registration, loading, duplicate detection, immutable checksums, missing files and invalid family/preset.
- [x] Run registry tests and observe missing behavior.
- [x] Implement path/metadata/numeric validation, atomic publication, locking, registration, revision history, submission copying and checksum checks.
- [x] Test invalid numbers, absent local context, ID/path traversal, symlinks, corruption, collisions, idempotency, additive revisions and explicit corrections; run tests to green.

## Task 2: CLI and dashboard

**Files:** Modify `src/hft/scripts/workflows.py`; create `model_registry/dashboard_template.html`, `model_registry/index.html`, `tests/test_registry_workflow.py`; modify `.gitignore`.

**Interfaces:** `build_registry_dashboard(root: Path, *, template: Path | None = None) -> Path`; `registry_main(argv: list[str] | None = None) -> int`. CLI: `uv run python -m hft.scripts.workflows registry register|evaluate|submission|validate|build`.

- [x] Write subprocess tests registering a model through YAML input and flags, importing evaluator reports, rebuilding a standalone HTML with escaped payload, and preserving old HTML on invalid data.
- [x] Observe failing tests, then implement CLI dispatch and report normalization with explicit timing scope.
- [x] Implement offline dashboard: filters/search/sorting, local/test columns, history/details/downloads, comparable-only charts and honest empty state. Use example project's palette and typography; no external assets.
- [x] Test partial test results without ZIP, explicit RAM units, repeated requests, incompatible comparisons and dangerous strings.
- [x] Add narrowly scoped Git exceptions and generate empty HTML; run CLI/registry tests to green.

## Task 3: Team skill and documentation

**Files:** Create `.agents/skills/register-model-result/SKILL.md`, `.agents/skills/register-model-result/agents/openai.yaml`, `model_registry/README.md`; modify root `README.md`; update `CHANGELOG.md` by adding only this task's entry.

- [x] Run isolated skill baseline scenarios before writing instructions: ambiguous DeepLOB versions, missing weights, partial test result and MiB units.
- [x] Write short instructions calling the actual CLI, with a complete example and required-data decisions. No automatic commits, measurements or uploads.
- [x] Run skill validator and independent scenarios with the skill; resolve observed gaps.
- [x] Document commands/YAML schema, measurements, revisions, integrity checks and Git workflow; link from root README.

## Task 4: Verification and handoff

- [x] Run targeted tests, existing artifact/workflow tests and then the full suite; report any baseline failures without changing unrelated code.
- [x] Run ruff check/format on changed Python files, validate skill and registry, rebuild dashboard deterministically.
- [x] Inspect dashboard in the available browser, including populated isolated fixture, interactions and mobile layout. Keep real registry empty.
- [x] Request one independent final review of scoped files/spec; reproduce and fix significant findings, re-run affected checks.
- [x] Verify final diff and preserve unrelated changes. Report local HTML, skill invocation, checks and Git author limitation.

## Execution ledger

- Plan prepared after user approved the design and requested implementation.
- Shared interfaces: Task 2 consumes Task 1 dictionaries and exceptions; Task 3 invokes Task 2 CLI. Task 4 verifies all three.
- Existing checkout retained by explicit user preference. No implementation agents delegated.

### Verification ledger

- Task 1 complete: real artifact tests observed RED, then passed.
- Task 2 complete: subprocess CLI/HTML tests observed RED, then passed.
- Task 3 complete: skill baseline and independent skill-use check completed; skill validator passed.
- Registry tests after final review: 37 passed. Four review regression scenarios observed RED and then GREEN.
- Final review: fixed missing-context supplementation, recoverable ZIP publication, and per-metric provenance. No deferred minors.
- Browser QA: empty/populated views, filters, search, comparable charts, details and relative file links checked through localhost. file:// and mobile viewport could not be independently verified with the available browser controls.
- Git note: only design and the explicitly requested skill are staged. The skill required explicit force-add because local .git/info/exclude hides all project skills. Existing DeepLOB/GPU changes remain outside this task.

- Final project environment verification: `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --no-sync pytest -q`: 315 passed, 1 skipped, 177 existing ONNX export/tracer warnings, 501.88 seconds.
- Ruff check and format passed for all four changed Python files. Registry validate reports zero models; build completed; skill validator passed.
- Independent final review: three P2 findings fixed, regression tests RED→GREEN; no deferred findings.
- Implementation remains local: commit blocked by missing Git author identity; no push/PR/merge attempted.

### Follow-up: registration from submission ZIP

User approved checkpoint-free registration. Extend existing register/read APIs
with artifact_type=submission_zip, keep exact ZIP under submissions/, validate
ONNX/deployment without executing Python. Permit first test_system evaluation,
keep absent training configuration/local score/RAM null. Update CLI default
source for ZIP, HTML download link, README and skill. Test ZIP registration,
idempotency, checksum corruption, missing members and later supplements before
implementation; preserve existing PT registration tests. Finally register the
user-supplied DeepLOB v2 ZIP with score .59974 and execution_seconds=3000.

- Submission follow-up: 42 registry/CLI tests passed. Supplied DeepLOB v2 ZIP registered and verified byte-for-byte, score .59974, time 3000 seconds, RAM/config/local score unknown.
- Follow-up review: no important findings. Minor deferred: ONNX/metadata signatures are checked, but DeepLOB state descriptor rank/exact-key restrictions are less strict than the bundled runtime; supplied archive satisfies runtime restrictions.
- Browser confirmed actual registered test score, time and primary ZIP download; default source selects test_system when no local results exist.
- Follow-up final suite: 320 passed, 1 skipped, 177 pre-existing ONNX export/tracing warnings in 457.32 seconds. Ruff check/format and skill validator passed; real registry validate reports 1 model. No commit/push performed.

### Follow-up: training data and epochs

- [x] Add failing CLI tests: store/merge a training summary, preserve artifact
  identity and evaluations; reject invalid counts and unknown instances.
- [x] Extend existing artifacts.py with validated optional training_summary and
  a locked mutation; workflows.py with training CLI. No new core modules.
- [x] Add table columns, detail summary and correct colspan; update README.
- [x] Record confirmed v3/v4 training facts, leave v2 unknown, rebuild HTML.
- [x] Run registry tests, ruff, validate and inspect rendered table/details.

Preserve pre-existing optimizer/resume edits and registry entries. No commit,
push or merge in this follow-up. Counts describe distinct training batches;
completed epochs must not be inferred from configured maximum epochs.

- Training summary follow-up: regression test observed RED (missing training
  action), then GREEN; 47 registry/CLI tests passed in 100.82 s. Ruff check
  and format passed for changed Python files; diff check and registry validate
  passed (3 models). Browser confirmed v3=1/1, v4=32/2, v2 unknown,
  v4 selection details and 640000 reported rows. Independent scoped review:
  no important findings. Original weights and evaluation history preserved.
