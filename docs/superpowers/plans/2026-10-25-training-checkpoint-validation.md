# Training checkpoint validation implementation plan

> **For agentic workers:** Use executing-plans for integration and dispatching-parallel-agents for independent file ownership. Track completion below.

**Goal:** Implement the approved training/checkpoint/validation specification and prepare a reviewable PR.
**Architecture:** Extend the existing modules, preserve old entry points and version-3 artifacts. The common training loop owns numerical safety, stage/cursor state and device execution.
**Tech Stack:** Python, PyTorch, NumPy, PyArrow, Hydra/OmegaConf, pytest, ruff, uv.
**Spec:** ../specs/2026-10-25-training-checkpoint-validation-design.md

## Global Constraints

- Python >=3.11, PyTorch >=2.5; no new core modules or dependencies.
- Preserve project definitions in Termins.md and existing fit/predict callers.
- Only this worktree and explicitly selected paths enter commits.
- Hardware throughput claims require actual T4 measurements.

## Review Focus

- A failed backward leaves both parameters and existing Adam moments unchanged.
- Restored cursor, optimizer, scheduler and RNG describe the same current weights.
- Finetune retains parent history without corrupting active-stage cursor validation.
- Independent timers and validation at the same position publish one checkpoint.
- Distributed tails and numerical failures cannot deadlock or duplicate observations.

## Shared interfaces

- TrainingConfig gains mode, optimizer_policy, cadence, validation options, strategy and scheduler/stability/loader/tuning/profiling dictionaries with validated defaults.
- TrainingState format 2 remains readable; runtime format 3 adds stage_id, train_history, provenance, baseline_validation, world_size and scheduler_updates.
- model._training_payload is the live checkpoint payload; save_model accepts training_payload=None and load sets model._resume_payload.
- BatchTrainingResult adds optional prediction_masks; TrainingStatistics adds attempts, skipped_updates, skip_reasons, state_resets, events and dropped_events, with legacy decoding.
- PyTorchModel initializes train_history, _resume_payload, _training_payload and stage metadata. Its old CPU predict path remains available.
- GPU evaluator accepts optional device, batch_size and chunk_length, and validation reads those from the passed training configuration.

### Task 1: Restore histories and extend persistence

**Files:** models/artifacts.py, models/progress.py; tests/test_artifacts.py, test_checkpoints.py, test_training_progress.py.
**Interfaces:** Consume TrainingState.to_dict/from_dict and model._training_payload. Produce version-aware save/load and finite statistics with skip counters.

- [ ] Write and run failing history-copy, runtime-payload and zero-update statistics tests.
- [ ] Implement artifact 4/legacy 3 reading; two-file atomic saving; public independent histories and optimizer/RNG payload.
- [ ] Extend statistics serialization and mask-aware metric collection; preserve legacy statistics decoding.
- [ ] Run targeted tests and inspect failures in the full suite before integration.

### Task 2: GPU validation and ordered data loading

**Files:** models/base.py, data/datasets.py, evaluation/evaluator.py; related dataset/evaluation tests.
**Interfaces:** Produce predict_on_device(data, *, device, batch_size=1, chunk_length=512), evaluate options, evaluate_checkpoints and SequenceDataset.loader(start_batch=0, num_workers=0, prefetch_factor=2).

- [ ] Write and run failing device-prediction, state-preservation, comparison and loader-order tests.
- [ ] Implement grouped inference and evaluation preserving masks, RNG and train network.
- [ ] Implement map-style DataLoader adapter without changing direct iteration.
- [ ] Run CPU tests and CUDA-conditional parity tests; report hardware skips.

### Task 3: Training stages, scheduler and transactional stability

**Files:** models/training.py, models/gru.py, models/deeplob.py; tests/test_training_stability.py, test_learning_rate.py, test_training_resume.py.
**Interfaces:** Produce validated TrainingConfig, versioned TrainingState, network clone_state/state_isfinite and shared recurrent recipe.

- [ ] Write and run failing finetune, changed-parameter, LR and nonfinite-update tests.
- [ ] Add fresh/resume/finetune selection and explicit optimizer policy.
- [ ] Implement successful-update LR schedules and bounded retry with one committed update per original chunk.
- [ ] Integrate histories and independent checkpoint triggers, including no-validation fits and all-skipped epochs.
- [ ] Verify uninterrupted CPU against stop/load/resume and preserved parent histories.

### Task 4: Performance controls and distributed execution

**Files:** existing models/training.py and scripts/workflows.py; tests/test_training_performance.py, test_distributed_training.py.
**Interfaces:** Consume normal fit_batch and validated config; produce profiling/tuning reports and DDP launch integration.

- [ ] Write and run failing isolated tuning, cursor, global-normalization and rank-failure tests.
- [ ] Prepare tensors per group of batches; bounded pinned prefetch and asynchronous CUDA transfers.
- [ ] Add profiling and state-isolated candidate measurement; preserve effective resume configuration.
- [ ] Add distributed groups, weighted loss, synchronized skip/retry, rank-0 validation/writer and per-rank RNG.
- [ ] Test CPU/Gloo multiprocess behavior; retain CUDA/NCCL tests for the target environment.

### Task 5: Configuration, documentation and compatibility

**Files:** training config presets, workflows, README.md, CHANGELOG.md, docs/model_workflows.md, Roadmap.md.
**Interfaces:** Existing Hydra train/evaluate entry points plus optional comparison/tuning/DDP settings.

- [ ] Add defaults and examples for finetune, resume, LR, checkpoint cadence and torchrun.
- [ ] Explain _resume_state and legacy optimizer behavior.
- [ ] Add point-to-file/function/test implementation report; distinguish implemented controls from unmeasured T4 speed.
- [ ] Run complete pytest, ruff check/format and git diff --check.

### Task 6: Review and pull request

**Files:** final branch diff and implementation report.

- [ ] Obtain fresh independent code review and resolve actionable findings with regression tests.
- [ ] Verify final staged scope and all outgoing commits; commit explicit paths only.
- [ ] Push the feature branch, create and attach the PR; leave merge to team review.

## Execution ledger

- 2026-10-25: User instructed implementation after reviewing the written specification. Proceeding with implementation in this worktree; no repeated scope approval.
- Pre-flight: persistence, statistics and evaluation interfaces above coordinate independent file ownership; training.py has one integration owner.

- Task 1: implemented; owned persistence/statistics verification 76 passed, plus final integrated target run.
- Task 2: implemented; 45 passed, 4 CUDA skips. Scoped lint/format passed.
- Task 3: implemented; final targets (including optimizer/RNG/scheduler parity and first-epoch stage regression) passed.
- Task 4: implemented; single-device probes and isolated-launch selection verified; Linux two-rank and target NCCL remain hardware/CI gates.
- Task 5: documentation/configuration implemented; all three Hydra presets composed successfully. Final target run: 49 passed in 188.85s.
- Review: independent read-only review identified stage collision, timeout, parent provenance; corrected. Follow-up found no further concrete P1 in launcher/prefetch.
- Ruling: preserve legacy tensor/tuple state recipes while preferring network state methods — backward compatibility — custom structured states must provide their own methods.
- Ruling: target GPU throughput is an external measurement gate — local PyTorch is CPU-only — hardware Roadmap item remains open until Kaggle evidence.
- Final suite is running on frozen source; its actual outcome will be added before delivery.
