# Grouped Validation Implementation Plan

> **For agentic workers:** Use superpowers:executing-plans inline after plan approval. Steps use checkbox syntax.

**Goal:** Enable independent validation.batch_size: 32 for CUDA local evaluation.

**Architecture:** Extend the existing PyTorchModel recurrent predictor with a validated runtime group size; wire it through existing workflows. Preserve public fit/predict/evaluate signatures, CPU sequential behavior, optimizer/checkpoint contracts and global metrics.

**Tech Stack:** PyTorch, Hydra/OmegaConf, NumPy, pytest, existing uv environments.

**Spec:** docs/superpowers/specs/2026-11-05-grouped-validation-design.md

## Global Constraints

- New workflow configs default validation.batch_size to 32; missing legacy section defaults to 1.
- Positive Python int only, bool rejected. Effective CPU group remains 1.
- No new core Python module, architecture field, checkpoint version or dependency.
- Keep current AK_research checkout, preserve existing changes; no automatic commits.

## Review Focus

- Independent state and source order across full groups, incomplete groups and short chunks.
- Duplicate seq_ix and invalid inputs rejected as before.
- Validation leaves original weights, device, train/eval mode and RNG untouched.
- Runtime evaluation group can change on resume without changing optimizer math.
- Model loaders, non-PyTorch predictors and old configs remain usable.

## Task 1: Common grouped predictor

**Files:** src/hft/models/base.py; tests/test_evaluation.py.

**Interfaces:** Add validated runtime PyTorchModel.validation_batch_size=1; keep public signatures. _predict_recurrent reads effective CUDA size and uses independent network.initial_state(len(group)). Preserve model-specific predict wrappers.

- [ ] Add AAA regressions: configured CUDA group shapes for GRU/DeepLOB, three full input batches with size 2 giving groups [2,1], CPU effective size 1, ordered outputs and independent states, group 1 exact control.
- [ ] Add invalid size tests (0,-1,True,1.5,'32',None), repeated IDs across group boundaries and input validation regressions.
- [ ] Run new tests against current code and record expected RED.
- [ ] Implement grouping in existing helper, retaining copied network/eval/inference_mode, chunk 512, float32 owned outputs and existing finite checks.
- [ ] Run targeted CPU/CUDA tests GREEN; confirm weights/mode/RNG unchanged and warmup/tail outputs preserved.

## Task 2: Config and workflow integration

**Files:** src/hft/configs/validation/default.yaml (new YAML only), src/hft/configs/workflow.yaml, src/hft/scripts/workflows.py; tests/test_configuration.py, tests/test_workflows.py, tests/test_training_resume.py as needed.

**Interfaces:** training.batch_size is independent. Existing train_from_config/evaluate_from_config resolve requested validation.batch_size, validate it and apply it to PyTorchModel. Legacy configs use 1. Non-PyTorch model prediction contract unchanged. Training's existing evaluate_validation snapshots inherit runtime setting; no training.py algorithm changes required.

- [ ] Write failing composition/workflow tests for default 32, override 8, missing section 1, invalid values and training batch size independence.
- [ ] Implement YAML composition and shared workflow setup without duplicating inference logic.
- [ ] Prove mini/full/limited validation during fit sees configured runtime size, standalone val/eval applies it, loaded artifacts and non-PyTorch predictors remain compatible.
- [ ] Verify checkpoint continuation can change evaluation group while preserving optimizer state and training settings.

## Task 3: Verification, docs and review

**Files:** docs/model_workflows.md, README.md, CHANGELOG.md; local evidence outputs/grouped-validation-integration-20261105.

**Interfaces:** Document validation.batch_size override, CUDA-only effective grouping, CPU/legacy defaults and independent training size.

- [ ] Compare integrated predictor against frozen original on same trained v4/v5 weights and 129 real validation batches; check all predictions, IDs, official WP, tails, weights and RNG. Reuse spike tolerances and run isolated paired timing including full evaluator.
- [ ] Run full CPU suite once plus CUDA evaluation/config/workflow/resume cases relevant to the change.
- [ ] Update docs, run Ruff changed paths and git diff --check.
- [ ] Fresh read-only implementation review of task-specific diff; resolve important findings with RED→GREEN and appropriate rechecks.
- [ ] Archive evidence and leave changes uncommitted in current checkout.
