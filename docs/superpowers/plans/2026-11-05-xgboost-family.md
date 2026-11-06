# XGBoost Family Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans inline after plan approval; one fresh read-only review at the end. Steps use checkbox syntax.

**Goal:** Deliver the first complete boosting family, XGBoost A-192, from configuration through CPU/CUDA training, artifacts, evaluation, registry and isolated CPU submission.

**Architecture:** Extend BaseModel using the approved models/boosting.py module. Keep persistence/registry in artifacts.py, metrics in evaluator.py and deployment in existing submission modules. A single self-contained NumPy feature-state implementation serves training, local prediction and generated solution.py.

**Tech Stack:** Python 3.11, NumPy, XGBoost >=3.4.1,<3.5, Hydra/OmegaConf, ONNX, ONNX Runtime, pytest, uv.

**Spec:** docs/superpowers/specs/2026-11-05-xgboost-family-design.md (approved by user).

## Global Constraints

- Work in AK_research; preserve initial dirty changes and index. No automatic commits, push or merge.
- Only new Python core module is approved src/hft/models/boosting.py. Evolve existing modules for their current responsibilities; no new feature/artifact/training packages.
- kind=boosting, engine=xgboost, model_ref=models/boosting/v1; external canonical 112 fields, internal exact A-192, two float32 outputs [t0,t1].
- CUDA default, explicit CPU override; no fallback on unavailable GPU/OOM or silent data-size reduction.
- First real run 512 train-batches ×1024 post-warmup rows, 300 rounds; no real run before implementation verification. Small training fixtures are allowed in tests.
- Fresh fit only; fit on loaded artifacts rejected. No AdamW/resume semantics added to boosting.
- Existing PyTorch formats 3/4 and GRU/DeepLOB deployment behavior stay compatible. Boosting artifact/deployment version 5.
- ZIP remains solution.py, model.onnx, deployment.json, <=20,000,000 bytes, CPU single-thread inference; runtime imports no hft/xgboost/torch.

## Review Focus

- Histories computed before row selection; warmup/reset, long EMA and arbitrary chunk boundaries preserve causality and schema order.
- Validation full matrix never materialized; early-stopping monitor uses only official scored rows and the same global WP.
- JSON vector-leaf base score, learning-rate treatment and strict threshold routing match native XGBoost.
- Artifact type/filename validation, registry identity and isolated ZIP support coexist with prior PyTorch and submission-only records.
- A CUDA request is proven to use GPU; CPU tests never mask CUDA compatibility failures.

## Task 1: Configuration and causal A-192 foundation

**Files:** Create src/hft/models/boosting.py, src/hft/configs/models/boosting/base.yaml, v1.yaml, src/hft/configs/training/boosting.yaml, tests/test_boosting.py. Modify tests/test_configuration.py, pyproject.toml, uv.lock.

**Interfaces:** A192FeatureState(feature_names), reset()->None, update(features: ndarray[112])->ndarray[192], transform(features: ndarray[N,112])->ndarray[N,192]; transform continues current state, caller resets between batches. BoostingTrainingConfig.from_config(mapping) with the spec's exact fields/defaults.

- [x] Snapshot initial tracked diff, touched files and runtime versions into outputs/xgboost-family-integration-20261105. Read applicable skills/AGENTS/Termins and verify current checkout. Run an existing focused baseline before edits; do not attribute old failures to this task.
- [x] Write AAA RED tests test_a192_schema_is_frozen (192 unique names, 98/31/51/12 families and SHA 8b05e802a50e0db1148dddcd1e0d5d42a3e669250635278fcb301c87743d3d2c), test_feature_step_chunk_batch_exact, test_feature_future_changes_do_not_affect_prefix, test_feature_reset_and_warmup and invalid schema/input cases.
- [x] Write config validation RED cases: bool/float/string/null where disallowed, positive limits, null limits, rows<=19901, valid device strings, no Torch-specific fields. Assert default device cuda, 512×1024, 300 rounds, early stopping null.
- [x] Record RED due to absent feature/config API; implement self-contained NumPy state and strict dataclass validation. Pin exact ordered names in v1.yaml from immutable source in spec; copy mathematics only, not research I/O or hardcoded paths.
- [x] Add dependency with uv and update lock together without unrelated upgrades; install resolved compatible package into test environments via uv. Record XGBoost version/build, driver and wheel choice. No production training yet.
- [x] Run new mathematical/config tests GREEN and Ruff on changed Python paths.

## Task 2: Native XGBoost training and local prediction

**Files:** Extend boosting.py; modify models/base.py type hints only as required, models/__init__.py; extend test_boosting.py and test_evaluation.py.

**Interfaces:** XGBoostModel(BaseModel), model_kind='boosting', engine='xgboost'; existing fit(data,*,val_data,training,checkpoint_dir), predict(data), create_predictor(), save(path), load(path). Native booster stored as booster; A-192 names/schema and resolved_config stored explicitly. No nn.Module/network attribute. Persistence methods delegate to Task 3.

- [x] Write RED tests test_boosting_fit_has_two_outputs, test_training_selection_is_frozen, test_transform_precedes_row_selection, test_invalid_train_val_overlap, test_one_shot_source_rejected, test_loaded_fit_rejected. Use varying real-shaped fixtures; force at least one nontrivial split using shallow tree parameter overrides and enough samples.
- [x] Implement selection using existing SequenceDataset.sample/select and matching deterministic ID selection for generic re-iterable inputs. Preallocate only sampled float32 X/y plus one full-batch feature buffer. Record actual IDs/positions/source fingerprint; null limits mean all. Do not modify dataset row-group contract.
- [x] Implement native hist/vector-leaf reg:squarederror fit, QuantileDMatrix, strict device preflight, four threads and seed. Constructor validates canonical external schema, permitted numerical-tree parameters and frozen feature order. Lazy XGBoost imports; existing Torch model imports remain usable.
- [x] Implement XGBoostPredictor with independent CPU booster snapshot and A192FeatureState. Local batch predict transforms one complete batch then uses vectorized native prediction; create_predictor uses update + native single-row prediction. Return independent PredictionBatch arrays in source order; reject duplicates/nonfinite inputs and outputs.
- [x] Add RED/GREEN tests for early stopping off/on: null creates no monitor matrix, enabled mode requires scored val_data, fixed 32-batch monitor, empty scored mask fails, global WP equals existing scorer (not mean per-batch WP), prefix best_round used in both prediction paths. Add round/RMSE/WP logging tests.
- [x] Run CPU fit/evaluation tests GREEN. Run small CUDA tests separately, inspect saved config/build/updater to prove GPU execution, verify requested unavailable CUDA and OOM propagate. CPU/CUDA models need not be identical; shapes/finite outputs and repeatability per backend must hold.
- [x] Final official val evaluation is streaming evaluate over supplied val_data with unchanged scoring policy and metric; persist monitor and full scopes separately in model state for Task 3.

## Task 3: Artifacts, final checkpoints and registry

**Files:** Modify models/artifacts.py; complete boosting.py save/load; tests/test_artifacts.py and tests/test_registry.py; model_registry/dashboard_template.html only if existing generic rendering cannot display the new family.

**Interfaces:** save_model/load_model dispatch by class/kind; new artifact metadata format=5, kind=boosting, engine=xgboost, weights='weights.json'. One native JSON plus metadata.yaml. Old PyTorch branches remain formats 3/4. Registry artifact_type='xgboost', preset models/boosting/v1. No generated dashboard or actual registry model records modified automatically.

- [x] RED tests test_boosting_artifact_roundtrip, test_boosting_artifact_rejects_corruption (schema hash/width/target count/engine/version/nonfinite values), test_artifact_no_overwrite and test_boosting_final_checkpoint; verify missing/unfitted model errors.
- [x] Implement atomic new/empty-directory publication in artifacts.py, native JSON validation/load on CPU, schema/hash/provenance/trained_rounds/best_round/history/reports in one metadata dict. save rejects incompatible Torch checkpoint payload arguments for boosting.
- [x] Final checkpoint_dir saves one completed round artifact using the same writer; model.fit on a loaded artifact fails explicitly. No periodic round checkpoint or continuation support in v1.
- [x] RED registry tests exercise register/read/checksum/report-artifact identity for native weights.json, mixed PyTorch/boosting/submission-only registry, duplicate identities and invalid family/preset. Preserve schema_version 1 semantics by adding an explicit supported artifact type.
- [x] Implement type-specific weight filename and validation in existing registry functions; never access network on boosting. Use existing training summary batches/rows/note; no invented epochs. Run artifact/registry tests GREEN plus existing Torch checkpoint/resume regressions.

## Task 4: Shared workflows and configuration loading

**Files:** Modify scripts/workflows.py; tests/test_workflows.py and tests/test_configuration.py; update configs only where composition tests require.

**Interfaces:** Public train_from_config/evaluate_from_config unchanged. Training config dispatch uses actual instantiated model (including artifact loader targets), BoostingTrainingConfig for XGBoost, prior TrainingConfig for PyTorch/legacy existing consumers. Model input_size=112 describes external inputs, never replaced by internal 192.

- [x] RED end-to-end fixture tests compose training=boosting + models/boosting@model=v1, override training.device=cpu and small limits/rounds, use separate disjoint train/valid IDs, train/save/load/evaluate. Assert correct schema, both outputs, official score and generated metadata.
- [x] RED tests for wrong training family, incompatible input feature schema, valid/invalid class and generic artifact loaders, old configs and DeepLOB feature_compile loader override preservation.
- [x] Implement minimal workflow dispatch and metadata integration. Validate bad configs before costly matrix construction. Defaults do not change global GRU training or output destinations; examples explicitly override outputs.artifact/report/submission.
- [x] Run workflow/configuration tests GREEN including prior GRU/DeepLOB integration, custom feature-width consumers and registered artifact loading.

## Task 5: ONNX export and isolated submission

**Files:** Modify submission/export.py, builder.py, runtime.py, check_runtime.py and registry submission validation in models/artifacts.py; tests/test_submission.py and test_registry.py. No additional core Python module.

**Interfaces:** export_boosting(model, output: Path)->Path; deployment version=5, kind=boosting, engine=xgboost_onnx, exact external/internal schemas/hash. ONNX float32 [N,192]→[N,2], stateless numerical vector-leaf TreeEnsembleRegressor. Runtime maintains A-192 NumPy history.

- [x] First write nontrivial RED export tests for shallow two-output trees trained on CPU/CUDA: both targets, nonzero vector intercepts, multiple rounds/learning rate, best-round prefix, constant tree, strict split threshold plus np.nextafter neighbors. Native JSON roundtrip is reference; no hand-built mock forest as sole proof.
- [x] Implement pinned native JSON→ONNX in existing export.py: splits, per-target leaf values, intercept, missing routes, no double shrinkage. Fail clearly on unsupported tree/objective/layout. If a consequential export obstacle appears, use systematic debugging and report blocker; never silently change estimator.
- [x] Builder inserts exact self-contained A192FeatureState source into generated solution.py. Existing runtime handles version 5 without imports of hft/xgboost/torch; preserve existing GRU/DeepLOB contents and metadata behavior.
- [x] RED/GREEN isolated tests check full 20000-event batches, warmup None, history beyond EMA64, independent seq reset and repeatability, native batch↔native step↔ONNX callback tolerance atol1e-5/rtol1e-4. Confirm actual ORT1.23.2 in separate uv environment; do not replace current environments' ORT globally.
- [x] Extend registry ZIP inspection for boosting ONNX [N,192] with external112 schema, exact three members and finite/valid graph. Reject tampered deployment/schema/weights; preserve old submission-only records.
- [x] Measure small-model and intended-size deployment CPU throughput/RAM/ZIP size in isolation. Tiny-test throughput is not proof of full 60-minute hidden-test runtime. Enforce 20MB and no overwrite; run existing GRU/DeepLOB ZIP tests GREEN.

## Task 6: Integration verification, documentation and first real run

**Files:** README.md, CHANGELOG.md, docs/model_workflows.md, model_registry/README.md where interfaces changed; this plan. Evidence only in outputs/xgboost-family-integration-20261105, first real run in a separate new outputs directory.

**Interfaces:** Document common CLI composition, explicit device, sampling, early stopping, fresh-fit-only boundary, checkpoint format, registry, ZIP and precision limits. New instructions are general and link Termins.md; local timings live in evidence/CHANGELOG, not interface definitions.

- [x] Run full CPU pytest once after source changes and targeted CUDA boosting tests; include artifact/registry/Torch-resume and existing feature-compile coverage relevant to changed imports/workflows. Record skips and actual test counts, not aggregate claims from partial runs.
- [x] Run Ruff check/format only changed paths and git diff --check. Create task-specific diff relative to initial snapshots, excluding prior dirty changes. Dispatch one fresh read-only implementation review per executing-plans; fix Important/Critical with RED→GREEN and focused reruns.
- [x] After green checks/review, run real-data feature parity and isolated complete ZIP parity on a small held-out sample; record all source/dependency/weight hashes and CPU throughput/RAM/size. Archive test fixtures without adding weights to Git.
- [x] Then launch the separately configured first real GPU fit: 512 sampled train-batches ×1024 rows, seed42, 300 rounds, LR and tree parameters from spec, early stopping off. Wait for existing GPU jobs rather than pausing/terminating them. Record selected IDs, peak RAM/VRAM, backend, duration, curves and any failure.
- [x] Perform streaming official full validation on 1873 valid-batches unless the user explicitly limits it; label any limit. Save native artifact and verified ZIP, report WP per target/global and counts. Do not compare its score with historical 32-dev figures as an identical protocol.
- [x] Do not populate model registry or submit externally without a separate request. Leave tracked changes uncommitted. Mark completion only when all contracted interfaces including isolated ZIP work; if real training fails, report exact partial state and retain evidence.

## Self-review / execution notes

All spec responsibilities map to Tasks 1–6. Cross-task state: Task1 schema/config→Task2 fit/predict→Task3 serialized identity→Task4 CLI→Task5 deployment→Task6 integrated proof. Save/load placeholders in Task2 are completed in Task3 before workflow tests. Export correctness is mandatory, not assumed by document approval. Default CUDA and actual test CPU overrides are distinct. The only proposed new core module was approved explicitly. No implementation begins until this plan is approved under writing-plans.

## Согласованное уточнение окружения

XGBoost 3.4.1 требует Python >=3.12. Пользователь согласовал отдельное Python 3.12 окружение для нативных CPU/CUDA операций XGBoost; основной проект и автономный ONNX submission сохраняют Python 3.11. Зависимость xgboost>=3.4.1,<3.5 добавляется с python_version>=3.12 marker. NumPy feature/config tests и прежние модели проверяются на 3.11, нативный бустинг — на 3.12; 3.11 при попытке native fit/load даёт явную ошибку окружения.
