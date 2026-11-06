# DeepLOB Feature Compile Implementation Plan

> **For agentic workers:** Use superpowers:executing-plans inline. User authorized implementation; no new execution-method question. Steps use checkbox syntax.

**Goal:** Add off/compile/compile_cuda_graphs for CUDA feature calculation, default compile.

**Architecture:** Runtime adapter in existing deeplob.py is active only during fit_batch and restored in finally. Persist the selected mode under resolved_config.runtime.feature_compile, separate from architecture. Existing artifact serialization already preserves this dictionary.

**Tech Stack:** PyTorch, Hydra/OmegaConf, pytest, uv.

**Spec:** docs/superpowers/specs/2026-11-05-deeplob-feature-compile-design.md

## Global Constraints

- Default `compile`; modes `off`, `compile`, `compile_cuda_graphs` only.
- CPU/prediction/validation/ONNX and incomplete shapes use eager.
- Compile feature chunks only; no LSTM compilation or new core module.
- Pure feature calculation may fall back before optimizer updates; CUDA OOM/context faults propagate.
- Existing architecture, state_dict, checkpoints and AdamW remain compatible.
- Work in existing AK_research checkout, preserve pre-existing diff, no automatic commits/push.

## Review Focus

- Resuming via generic or class loader preserves the saved mode unless explicitly overridden.
- Changing runtime mode never aliases or mutates architecture or invalidates optimizer resume.
- Compiler failure disables compilation through the remainder of fit, without retrying backward.
- Cached callable must not leak through network deepcopy, checkpoint, inference or exception paths.
- New fit/device/shape/mode rebuilds cache; tail groups do not induce new graphs.

## Task 1: Runtime configuration and persistence

**Files:** Modify src/hft/models/deeplob.py, src/hft/configs/models/deeplob/base.yaml, src/hft/scripts/workflows.py. Create tests/test_deeplob_compile.py.

**Interfaces:** DeepLOBModel(feature_compile: str = "compile"); validated read/write feature_compile property backed by resolved_config.runtime.feature_compile. Getter defaults to off for legacy loaded configs. Existing save/load persists runtime without artifact module edits. Loader workflow removes feature_compile before invoking a loader and applies the explicit override to DeepLOBModel afterwards; absence preserves stored selection.

- [x] Write tests for default/modes/invalid values, Hydra composition, runtime roundtrip, legacy missing field, architecture isolation, generic/class workflow loading with explicit override and preserved mode.
- [x] Run new tests and observe failures before implementation.
- [x] Implement property, config and workflow handling, preserving existing root runtime config.
- [x] Run tests/test_deeplob_compile.py excluding CUDA/runtime-adapter tests; expect PASS.

## Task 2: Training-only compiled adapter

**Files:** Modify src/hft/models/deeplob.py; extend tests/test_deeplob_compile.py.

**Interfaces:** Private _CompiledFeatureChunk(branch, mode, shape) callable accepts tensor features/state and returns tensor features/state. Model fit clears runtime cache, fit_batch scopes adapter substitution with finally. Cache key identifies branch, device, dtype, group size, chunk length and mode. Adapter disables itself on safe compiler errors; model propagates this failure flag through current fit.

- [x] Write failing behavior tests: safe fallback, sticky disable, no state mutation, tail routing, CUDA faults propagate, no backward retry, clean callable after errors, cache reuse/reset, CPU/off/no-branch bypass.
- [x] Run tests and observe missing adapter/behavior failures.
- [x] Implement lazy fullgraph/static torch.compile, checked CUDA Graph step marking and owned output clones. Log requested/effective modes. Leave optimizer, device placement and loops to existing training modules.
- [x] Run CPU tests for adapter and persistence, expect PASS.

## Task 3: CUDA, resume, ONNX and documentation

**Files:** Extend tests/test_deeplob_compile.py and existing docs/model_workflows.md, CHANGELOG.md; update this plan with evidence.

**Interfaces:** Existing fit/save/load/export APIs and feature_compile property from Task 1; no additional public API.

- [x] Write/run CUDA tests for actual production adapter in both modes, full chunks plus tails, feature/state/gradient/AdamW tolerance, multiple calls and output ownership; check predictor and state_dict remain clean. CUDA tests skip on CPU.
- [x] Add epoch checkpoint continuation test that switches modes and proves restored AdamW step counters; add byte-identical ONNX exports for fixed weights in all modes.
- [x] Run appropriate existing DeepLOB/config/workflow/checkpoint/resume tests, then full CPU suite once; CUDA-specific tests run sequentially in CUDA environment. Use uv, OMP/MKL threads bounded, compiler workers=1 in test environment.
- [x] Document constructor, YAML, continuation override, effective logs and fallback; no unconditional speed claim.
- [x] Ruff changed paths and git diff --check; request one fresh read-only review scoped to this task's incremental diff. Resolve important findings and preserve unrelated changes.

## Execution ledger

Evidence and initial snapshots: outputs/deeplob-feature-compile-integration-20261105/.
Task commits are intentionally omitted under the approved spec; archive process evidence before cleanup instead of relying on Git history.

Verification: 385 CPU cases and all 15 CUDA-only cases covered; 400 current cases collected. Independent review had no findings. Ruff check/format and diff check passed. Details: outputs/deeplob-feature-compile-integration-20261105/verification.json.
