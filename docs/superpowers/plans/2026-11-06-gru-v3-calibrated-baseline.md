# GRU v3 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Import the original baseline ONNX as GRU v3, calibrate on discovery, compare on verification and build a portable submission.

**Architecture:** Extend the existing GRU, training, artifacts, evaluator, workflow and submission modules. Keep network bytes unchanged and apply a separately stored float32 affine correction. Native execution in AK_research; preserve existing staged and unstaged boosting work.

**Tech Stack:** NumPy, ONNX Runtime CPU, Hydra/OmegaConf, PyArrow, pytest.

**Spec:** docs/superpowers/specs/2026-11-06-gru-v3-calibrated-baseline-design.md

## Global Constraints

- format 7, kind=gru, engine=onnxruntime, model_ref=models/gru/v3; weights.onnx and metadata.yaml.
- Original graph: features [1,1,112], hidden_0/hidden_1 [1,1,128], prediction [1,1,2], next_hidden_0/next_hidden_1 [1,1,128], all float32.
- Calibration uses clipped labels, absolute-label weights and unclipped raw predictions; variance <=1e-12 fails.
- Seed 20261105; BLAKE2b digest_size=16 of seed:split:seq_ix; split sorted IDs in half.
- Only need_prediction AND is_scored contributes. Verification never changes coefficients.
- Python 3.11 / ORT 1.23.2 portable ZIP; retain old formats and CLI.
- No automatic registry addition, commit or push. Preserve the initial Git index.

## Review Focus

- Corrupt cache identity or incomplete writes must not silently reuse another experiment.
- Invalid input/output must not advance streaming state.
- Changed source weights and malformed affine parameters must fail before prediction.
- Registry ZIP/native identity must use the ONNX file rather than weights.pt.
- Empty, zero-weight and constant predictions must fail explicitly during fitting.

### Task 1: Weighted calibration statistics

**Files:** models/training.py; tests/test_gru_pretrained.py (paths under src/hft unless tests).
**Interfaces:** produces AffineCalibrationStats.add(targets,predictions,mask), merge, to_dict/from_dict, fit()->dict(a,b).
- [x] Write tests comparing chunked accumulation against independent weighted least squares, clipping labels only; zero-weight/variance errors and serialized merge.
- [x] Run tests and observe missing API failure.
- [x] Implement float64 moments and float32 coefficients in existing training.py.
- [x] Run focused tests; expected pass. Record task in ledger; keep uncommitted.

### Task 2: Frozen ONNX model and native artifacts

**Files:** models/gru.py, models/artifacts.py, models/__init__.py; tests/test_gru_pretrained.py.
**Interfaces:** PretrainedGRUModel(source, input_size=112, output_size=2), create_predictor(raw=False), metadata for format7; predictor reset/predict_step.
- [x] Add real synthetic ONNX fixture with two recurrent states; tests raw/bound parity, state reset, ownership, invalid inputs, frozen fit, native save/load, SHA and parameter corruption.
- [x] Observe failures; implement validated ONNX import and two-bank binding, persistence and dispatch in existing modules.
- [x] Run focused tests; expected pass. Record task; keep uncommitted.

### Task 3: Submission and registry compatibility

**Files:** submission/export.py, builder.py, runtime.py; models/artifacts.py; scripts/workflows.py; tests/test_gru_pretrained.py.
**Interfaces:** build_submission accepts pretrained GRU; registry artifact_type=onnx, format7 inspection.
- [x] Tests portable ZIP predictions/99 warmup/reset, native and ZIP registry roundtrip, wrong schema/hash/coefficients rejection.
- [x] Observe failures; implement format7 branches and ONNX copying, preserve legacy paths.
- [x] Run tests and existing GRU/DeepLOB/boosting/registry regressions; expected pass. Keep index unchanged.

### Task 4: Resumable calibration workflow

**Files:** evaluation/evaluator.py, scripts/workflows.py, configs/models/gru/v3.yaml, configs/calibration/default.yaml; tests/test_gru_pretrained.py.
**Interfaces:** calibration_split(ids,seed); calibrate_from_config(cfg); python -m hft.scripts.workflows calibrate [Hydra overrides].
- [x] Test deterministic disjoint splits, masked fitting, verification targets cannot change coefficients, resumed equality, changed weights/data/mask/coefficients invalidates cache.
- [x] Observe failures; implement atomic per-batch stats with content-hash identity, discovery fit, verification raw+calibrated in one inference pass and final report.
- [x] Run focused and full pytest; expected pass (report any preexisting failures). Run ruff on changed Python.

### Task 5: Benchmark, full experiment and documentation

**Files:** README.md, CHANGELOG.md, docs/model_workflows.md; ignored outputs/gru-v3-calibrated-20261106.
**Interfaces:** consumes calibrate CLI, native artifact and ZIP.
- [x] Benchmark alternating plain ORT and bound runtime with exact raw prediction/state comparison on same events and one CPU thread.
- [x] Run full discovery936/verification937 and save manifest, coefficients, score, elapsed time, RAM and versions.
- [x] Build and verify ZIP with official Python3.11/ORT1.23.2; expected prediction equality within stated tolerances.
- [x] Update usage/docs, run final tests and fresh read-only review. Correct important findings with failing tests first.
- [x] Confirm initial index hash unchanged and report concrete artifacts and metrics; no commit/push/registration.
