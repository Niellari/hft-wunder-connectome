# Deferred Reporting Implementation Plan

> **For agentic workers:** Use superpowers:executing-plans inline; user already requested implementation of the discussed approach. Steps use checkbox syntax.

**Goal:** Defer CUDA reporting transfers to the end of each group of batches without changing optimizer math or public contracts.

**Architecture:** Extend existing fit_recurrent_batch in training.py with local CUDA-only detached statistics and predictions buffers. Existing TrainingStatistics, model-specific fit_batch, validation, artifacts and checkpoints retain their responsibility and interfaces.

**Tech Stack:** PyTorch, NumPy, pytest, uv, existing CUDA environment.

**Spec:** docs/superpowers/specs/2026-11-05-deferred-reporting-design.md

## Global Constraints

- CUDA automatically uses deferred statistics and predictions; CPU stays on the original path.
- Preserve loss/masks/backward/FP64 clipping/finite checks/AdamW order and DEBUG diagnostics.
- Preserve independent NumPy float32 outputs, target-derived output width and TrainingStatistics accumulation order.
- No new configuration, core module, dependency or artifact version. No automatic commits.
- Keep existing AK_research checkout and preserve all unrelated changes.

## Review Focus

- collect_predictions=False allocates no prediction buffer but returns complete statistics.
- Warmup-only chunks and short tails preserve state and optimizer update counts.
- NaN/Inf still fail before updates; optimizer exceptions are never retried.
- Detached buffers retain no training graphs; returned arrays do not alias across batches.
- Checkpoint/validation never see pending GPU statistics; CPU behavior and DEBUG stay compatible.

## Task 1: CUDA buffering and regression

**Files:** Modify src/hft/models/training.py and tests/test_training.py.

**Interfaces:** fit_recurrent_batch signature and BatchTrainingResult unchanged. Local GPU output shape uses len(batches), len(steps), targets.shape[-1]. Three vectors flush through the existing add_step call before return.

- [x] Write CUDA GRU/DeepLOB transfer-count regression for two chunk lengths, with complete-statistics and output checks.
- [x] Run against old code; expect excess per-chunk copies/scalar reporting reads (RED).
- [x] Implement local detached buffering and final transfer; preserve CPU statements and training operations.
- [x] Run regression and targeted existing training tests; expect PASS.

## Task 2: Correctness and continuation

**Files:** Extend tests/test_training.py; use local evidence under outputs/deferred-reporting-integration-20261105.

**Interfaces:** Existing progress, artifact load and optimizer continuation APIs; no schema additions.

- [x] Exercise collection off, warmup, tails, nonfinite loss/norm, optimizer failure and DEBUG diagnostics.
- [x] Compare production helper against frozen pre-change helper on real data, with per-step parameter/gradient/AdamW and prediction/statistics checks; compare CPU and both CUDA model families.
- [x] Run existing CUDA checkpoint/validation/compile tests and relevant CPU training/monitoring/resume tests; run full CPU suite once.
- [x] Short timing smoke on production helper vs frozen baseline, including final reporting flush; do not claim speed from a concurrent GPU workload.

## Task 3: Documentation and review

**Files:** Modify docs/model_workflows.md, README.md, CHANGELOG.md; finish this plan.

**Interfaces:** User-facing behavior described without a new flag; recorded benchmark remains an estimate.

- [x] Document group-scoped CUDA reporting, memory dependence on group size, DEBUG behavior and unchanged returned values.
- [x] Ruff changed paths and git diff --check.
- [x] Independent read-only review of task-specific incremental diff; address important findings with RED→GREEN and appropriate checks.
- [x] Archive verification and process evidence, leaving changes uncommitted.
