# DeepLOB v4/v5 Implementation Plan

> **For agentic workers:** Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox syntax for tracking.

**Goal:** Add nested causal feature branches with 48/94 derivatives to DeepLOB.

**Architecture:** Extend the existing DeepLOB module with a fixed-schema causal generator and MLP F→32→16. Concatenate its output with Inception before LSTM; preserve old presets and artifact schemas when disabled.

**Tech Stack:** PyTorch, Hydra/OmegaConf, NumPy test oracle, ONNX opset17, ORT CPU.

**Spec:** ../specs/2026-11-05-deeplob-v4-v5-features-design.md (approved).

## Global Constraints

- Work in AK_research as requested; no new worktree, commits, push or PR publication.
- External112/input and2/output; v4=48,v5=94; no new core Python modules.
- Float32 causal history, reset each батч, preserve arbitrary chunk boundaries.
- Common training/artifacts/evaluation stay in existing responsible modules.
- Existing production defaults, old state_dict keys and architecture metadata remain compatible.
- No full training, no site submission. Smoke training, exports and local timing only.
- User explicitly requested implementation after design approval; execute inline without another handoff question.

## Review Focus

- Absent history versus real zero: test first-row validity and constant nonzero streams (Task1).
- Short chunks and group independence: test one-step, uneven chunks and independent resets (Tasks1/2).
- Name ordering/malformed schema: test canonical parsing and rejection of duplicates, bad horizons/types (Task1).
- Old artifacts and fresh reset: test unchanged disabled metadata/keys and loaded predictions (Task3).
- Export state acceptance: compare every ONNX state and callback rollback/reset (Task3).

### Task 1: Generator and explicit feature presets

**Files:** src/hft/models/deeplob.py, src/hft/configs/models/deeplob/{base,v4,v5}.yaml; tests/test_deeplob_features.py.
**Interfaces:** `_CausalFeatureBranch(names,hidden_size=32,output_size=16)` owns schema and feature calculations; `initial_state(batch_size)` and `features(features,state)` produce raw derivative tensor plus packed next state. Forward applies MLP.

- [x] Write independent NumPy oracle tests for exact 48/94 preset schemas, selected derivatives, validity, constant/sudden changes, reset and arbitrary chunk sizes; name validation cases.
- [x] Run targeted tests and record expected missing-feature failures.
- [x] Implement private branch in existing deeplob.py; packed16*S+E+16 float history. Add explicit YAML ordered lists from approved spec; no runtime Git/JSON dependency.
- [x] Verify oracle, chunk equivalence, finite state and schema validation tests pass.

### Task 2: Network integration and compatibility

**Files:** src/hft/models/deeplob.py; tests/test_deeplob_features.py; tests/test_configuration.py.
**Interfaces:** DeepLOBNetwork/DeepLOBModel optional extra_feature_names=(),extra_hidden_size=32,extra_output_size=16. Extra state immediately before h/c; existing fit/initial_state/detach unchanged in responsibility.

- [x] Test v4/v5 instantiate, 92266/93738parameters, seven states, full-vs-chunk causality and group independence. Test disabled old keys/metadata and invalid dimensions.
- [x] Observe tests fail before integration.
- [x] Integrate canonical raw branch before permutation, concatenate16 before LSTM112; only save active branch settings in architecture.
- [x] Run DeepLOB and configuration suites.

### Task 3: Training, persistence and autonomous deployment

**Files:** tests/test_deeplob_training.py; tests/test_deeplob_export.py; existing model module only if contract defect found.
**Interfaces:** Existing fit/save/load/export/build_submission; deployment format4 unchanged.

- [x] Add tests for gradients into extra MLP, several chunks, reset stability, artifact schema round-trip, both full presets ONNX states, ZIP callbacks reset/rollback.
- [x] Run tests; fix contract defects by RED→GREEN if uncovered.
- [x] Verify model/feature outputs rtol1e-4/1e-5 and raw derivatives rtol1e-5/1e-6, immutable old artifact metadata and state keys.
- [x] Run full project pytest once and report any pre-existing failures.

### Task 4: Real-data CPU benchmark

**Files:** ignored outputs/deeplob-v4-v5-implementation/ benchmark config/script/results.
**Interfaces:** build_submission artifacts from new presets; same five real батчи as earlier experiment.

- [x] Produce small real-data smoke-trained artifacts in ignored outputs; avoid claims about quality.
- [x] Verify feature oracle on100000events and exported callback parity with network on selected real prefixes.
- [x] Five alternating paired repetitions v3-v4 and v3-v5, one CPU/ORT thread,1000event warmup,100000events/pass. Separate fresh-process RSS and init timing.
- [x] Save raw times, hashes, schema, source provenance, ZIP sizes, parity and limitations. No platform-time guarantee.

### Task 5: Documentation and final review

**Files:** docs/model_workflows.md, CHANGELOG.md; plan checkboxes and ignored progress log.

- [x] Document v4/v5 configuration, model-local history and artifact compatibility; record results in changelog/report.
- [x] Run scoped ruff and final necessary checks after changes.
- [x] Request fresh whole-change code review as required by executing-plans; resolve important findings with reproducing tests and full suite when justified.
- [x] Deliver local file links, commands, actual benchmark findings and material limitations. No commit/push.

## Progress ledger

Detailed execution evidence and rulings: outputs/deeplob-v4-v5-implementation/progress.md.
