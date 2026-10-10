# Model Workflows Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Train and save a GRU through a reusable model contract, evaluate the
saved artifact with the official metric, and build an independent submission.

**Architecture:** A re-iterable sequence source feeds a model adapter and a
streaming evaluator. A separate predictor owns sequence state. Hydra composes
shared and participant configs; the builder exports and independently checks
an ONNX runtime without packaging the training stack.

**Tech Stack:** Python >=3.11, uv, NumPy, PyArrow, PyTorch, Hydra 1.3,
OmegaConf 2.3, ONNX, ONNX Runtime, pytest and Ruff.

**Spec:** [Approved design](../specs/2026-10-10-model-workflows-design.md)

## Global Constraints

- Preserve public exports and scoring behavior in hft.utils.
- Keep solution.py under src/hft; do not introduce a repository-root solution.py, baseline/ directory or cli/ directory.
- Common code never imports participants or assumes Nikita.
- All relative data/artifact paths resolve against an explicit repository root.
- Use uv and update pyproject.toml and uv.lock together for dependencies.
- Work on a thematic branch; preserve unrelated user changes.
- Defaults: 112 inputs, 128 hidden units, two layers, dropout 0.
- Training uses AdamW and raw-target MSE; warm-up is excluded from loss.
- Sequence length is 20,000; warm-up is steps 0 through 98.
- The scoring mask is need_prediction AND is_scored.
- Reject archives over 20,000,000 bytes; refuse existing submission files.
- Target environment: Linux Python 3.11, 1 vCPU, 16 GB RAM, no internet and 60 minutes for the entire hidden test.
- No full-dataset training or benchmark is required for implementation verification.
- LSTM, tsai, boosting and ensembles are future deliveries, not first-stage adapters.

## Review Focus

1. A failed generator halfway through evaluation must not publish a success report (Task 3).
2. Empty datasets and epoch iterators must fail instead of saving an untrained artifact (Task 4).
3. Nested manifest filenames must not escape the selected artifact directory (Task 4).
4. Invocation and output paths containing spaces must work in subprocess checks (Task 6).
5. Invalid submission order must be rejected without silently advancing stored state (Task 6).

## File map and public types

All paths below are relative to the repository root. Leave unrelated files
untouched. Existing script placeholders are completed in their current locations.

- `src/hft/data/datasets.py`: SequenceBatch, SequenceDataset, input validation.
- `src/hft/data/masks.py`: external-mask alignment by keys.
- `src/hft/models/base.py`: BaseModel, BasePredictor, PredictionBatch.
- `src/hft/models/training.py`: TrainingConfig, EpochRecord, GRU training helpers.
- `src/hft/models/gru.py`: GRUNetwork, GRUModel, GRUPredictor.
- `src/hft/models/artifacts.py`: versioned manifests and explicit load_model.
- `src/hft/evaluation/evaluator.py`: EvaluationReport and streaming evaluate.
- `src/hft/configuration.py`: compose_notebook_config and relative path handling.
- `src/hft/configs/`: installed shared configuration groups.
- `src/hft/scripts/workflows.py`: application functions called by thin scripts.
- `src/hft/submission/export.py`: GRU single-step ONNX export and comparison.
- `src/hft/submission/runtime.py`: independent generated solution runtime.
- `src/hft/submission/builder.py`: archive construction and isolated verification.
- `src/hft/submission/check_runtime.py`: stdlib/NumPy callback check harness.
- `tests/`: contract, data, training, scoring, configuration and deployment tests.

Interface conventions used by every task:

- `SequenceBatch(seq_ix: int, steps: np.ndarray, features: np.ndarray,
  targets: np.ndarray | None, need_prediction: np.ndarray,
  is_scored: np.ndarray | None)`.
- `SequenceDataset(path: Path, *, mask_path: Path | None = None,
  max_sequences: int | None = None)` implements `Iterable[SequenceBatch]`.
- `PredictionBatch(sequence: SequenceBatch, predictions: np.ndarray)` exposes
  seq_ix and steps as properties. It carries its source batch so evaluation
  does not read the dataset twice. Predictors never receive the source targets.
- `BaseModel.predict(data: Iterable[SequenceBatch]) -> Iterator[PredictionBatch]`.
- `BasePredictor.predict_step(features: np.ndarray) -> np.ndarray` and reset().
- `BaseModel.fit(train_data: Iterable[SequenceBatch], *,
  val_data: Iterable[SequenceBatch] | None = None,
  training: TrainingConfig) -> Self`.
- `BaseModel.save(path: Path) -> None`, concrete load(path: Path) -> Self,
  and create_predictor() -> BasePredictor.
- Training inputs must be re-iterable; one-shot generators are rejected before
  multi-epoch fitting. Prediction and evaluation may consume one-shot sources.

### Task 1: Streaming sequence data and model contracts

**Files:** Create data/__init__.py, data/datasets.py, data/masks.py,
models/base.py and tests/conftest.py, tests/test_datasets.py,
tests/test_model_contract.py. Modify models/__init__.py for public exports.

**Interfaces:** Produce SequenceBatch, SequenceDataset, PredictionBatch,
BaseModel and BasePredictor with the signatures above. Implement BaseModel's
common predict loop; reset a fresh predictor before each sequence.

- [ ] Write fixtures that create complete 20,000-row Parquet groups with
  112 shuffled physical feature columns and deterministic float32 values.
  No real competition data is required for automated tests.
- [ ] Write `test_named_feature_order_and_reiteration`: assert two iterations
  return identical arrays, shape (20_000, 112), official feature order, and
  max_sequences=1 yields one complete sequence.
- [ ] Write malformed-input tests for missing columns, duplicate IDs, wrong
  step order/length, inconsistent need_prediction and nonfinite features.
  Assert informative ValueError errors, not incomplete evaluation output.
- [ ] Write external-mask tests: scrambled keys align correctly; duplicate,
  missing, extra, mismatched embedded and warm-up-selected keys fail.
- [ ] Write predictor contract tests: different sequence IDs reset state;
  all 20,000 steps, including warm-up, are passed; input targets are absent;
  returned arrays have shape (20_000, 2) and dtype float32.
- [ ] Run `uv run pytest tests/test_datasets.py tests/test_model_contract.py -q`;
  confirm failure because the new interfaces are absent.
- [ ] Implement projection and validation using PyArrow row groups. For an
  external mask use bounded row-group data and keyed matching, checking group
  IDs and the complete key set; never load all mask rows into a dictionary.
- [ ] Run the same command; expect all tests pass. Commit only these files.

### Task 2: Compatible configuration and repeatable invocation

**Files:** Modify pyproject.toml and uv.lock together. Create configuration.py,
configs/__init__.py, configs/workflow.yaml, configs/data/connectome.yaml,
configs/training/default.yaml, configs/models/gru/v1.yaml and v2.yaml,
tests/test_configuration.py.

**Interfaces:** Produce `compose_notebook_config(config_dir: Path,
config_name: str, *, project_root: Path, overrides: list[str] | None = None)
-> DictConfig`, `resolve_path(project_root: Path, value: str) -> Path`, and
`TrainingConfig.from_config(config: Mapping) -> TrainingConfig` in training.py.
Introduce the dataclass here; Task 4 implements training.

- [ ] Add `hydra-core>=1.3.2,<1.4`, align OmegaConf to `>=2.3,<2.4`, add
  `pytest>=8,<10` to dev, then resolve and sync with uv. This setup belongs to
  the configuration deliverable. Preserve unrelated dependency constraints.
  Hydra 1.3.2 declares OmegaConf >=2.2,<2.4 in its tagged requirements file:
  https://github.com/facebookresearch/hydra/blob/v1.3.2/requirements/requirements.txt.
- [ ] Write failing tests for repeated notebook composition, composition from
  another cwd, selection `models/gru@model=v2`, interpolation and overrides.
  Check existing analysis_baseline.yaml still loads with OmegaConf.load.
- [ ] Write validation tests for epochs<=0, chunk_length<=0, nonpositive or
  nonfinite learning rate, negative/nonfinite weight decay and invalid gradient
  clipping. Reject boolean values where integer parameters are expected.
- [ ] Run `uv run pytest tests/test_configuration.py -q`; confirm red.
- [ ] Implement config loading without leaked global Hydra state. Explicit
  project_root overrides the shared invocation-directory default. Disable
  Hydra chdir. Package YAML files and include an importable configs package.
- [ ] Shared training defaults: epochs=1, chunk_length=512, learning_rate=0.001,
  weight_decay=0, gradient_clip=1, device=cpu, seed=42. Model v1 is 128 units,
  two layers, dropout=0; v2 is 64 units with the same remaining settings.
  Data configs contain paths, split, optional mask and max_sequences=null.
  Output artifact/report/ZIP paths are explicit configurable fields.
- [ ] Run configuration tests and `uv lock --check`. Build a wheel and inspect
  its members to verify YAML inclusion. Commit configuration and lock together.

### Task 3: Global evaluator with bounded memory

**Files:** Create evaluation/__init__.py, evaluation/evaluator.py and
tests/test_evaluation.py. Preserve hft.utils arithmetic.

**Interfaces:** Consume BaseModel.predict and PredictionBatch.
Produce `evaluate(model: BaseModel, data: Iterable[SequenceBatch], *,
split: str, scoring_policy: str = "official",
artifact: str | None = None, max_sequences: int | None = None)
-> dict[str, object]`. Report writing is a workflow responsibility.

- [ ] Write `test_global_metric_matches_reference`: two complete sequences
  with different means/masks; concatenate selected rows only in the test and
  compare both target scores and their mean to weighted_pearson at atol=1e-12.
- [ ] Write tests for no selected rows, absent official masks, invalid required
  predictions on unscored rows, and the explicit train diagnostic policy
  `need_prediction`. Assert no implicit substitution of that policy.
- [ ] Write `test_failed_stream_does_not_return_success`: a source yields a
  valid batch then raises; evaluation propagates the error.
- [ ] Run `uv run pytest tests/test_evaluation.py -q`; confirm red.
- [ ] Implement one GlobalAccumulator over batches. Return its original metric
  fields plus split, limit, artifact and elapsed_seconds. Validate batch/step
  alignment and output dtype/shape. Do not mutate targets or predictions.
- [ ] Run the evaluator tests; expect pass. Commit the evaluator task.

### Task 4: Trainable GRU and complete inference artifacts

**Files:** Complete models/gru.py and models/training.py. Create
models/artifacts.py, tests/test_gru.py, tests/test_training.py and
tests/test_artifacts.py. Modify models/__init__.py.

**Interfaces:** Produce `GRUNetwork(hidden_size=128, num_layers=2, dropout=0.0)`
with forward(features, hidden)->(predictions, next_hidden),
`GRUModel(hidden_size=128, num_layers=2, dropout=0.0)` implementing BaseModel,
GRUPredictor, `load_model(path: Path) -> BaseModel`, and epoch history records
with epoch, training MSE, optional validation report and selected epoch.

- [ ] Write failing step/reset tests, independent predictor-instance tests,
  and vectorized-network versus repeated-step comparison (rtol=1e-4,
  atol=1e-5). Parameterize hidden_size and num_layers; reject invalid dimensions
  and dropout. Prediction rejects use before fit/load.
- [ ] Write a deterministic easy synthetic task with hidden_size=4 and one
  layer. Fit several epochs; assert loss decreases and fitted weights change.
  Perturb only warm-up labels and assert identical training outcomes; perturb
  warm-up features and assert state-dependent outcomes change.
- [ ] Instrument chunk forward calls in a test: incoming state equals the
  preceding output numerically, has no prior autograd history, and resets at
  the next sequence. Check all-warm-up chunks skip optimizer updates.
- [ ] Test empty datasets, one-shot multi-epoch iterators, unavailable devices
  and nonfinite losses fail. Check validation labels never cause gradient
  updates and the best-scoring epoch's weights are restored.
- [ ] Write round-trip persistence and incompatible-format tests, including
  feature/target order, tensor shapes, unknown kind, existing nonempty directory
  and manifest weight paths escaping the artifact directory.
- [ ] Run `uv run pytest tests/test_gru.py tests/test_training.py tests/test_artifacts.py -q`;
  confirm red, then implement the adapter, training loop and artifact handling.
- [ ] Seed before reconstructing initial weights inside fit; fit starts a new
  training run rather than resuming an earlier optimizer. Carry hidden state
  through contiguous chunks and detach after each chunk's update. Accumulate
  MSE by number of selected target elements, not by mean of chunk means.
- [ ] Use CPU state_dict persistence, weights_only=True loading, format_version=1,
  kind=gru and validated manifest filenames. Store resolved model/training
  config, feature/target order, seed and epoch history. Snapshot predictors
  independently so fitting cannot change a previously created runtime.
- [ ] Run Task 4 tests and the Task 1-3 suites; expect pass. Commit the model
  and persistence implementation without baseline ONNX weight conversion.

### Task 5: Runnable train, validate and evaluate workflows

**Files:** Create scripts/workflows.py, scripts/train/train.py,
scripts/validate/validate.py and required __init__.py files. Complete
scripts/evaluate/evaluate.py. Create tests/test_workflows.py.

**Interfaces:** Produce `train_from_config(cfg: DictConfig) -> Path`,
`evaluate_from_config(cfg: DictConfig, *, validation_only: bool = False)
-> dict[str, object]`. Thin @hydra.main entry points call these functions.

- [ ] Write subprocess tests using temporary complete synthetic train/valid
  Parquet groups, hidden_size=4 and one epoch. Assert train saves a loadable
  artifact; validate and evaluate write matching global metric JSON reports.
- [ ] Test external --config-path/--config-name, absolute project_root, paths
  resolved from another cwd, and max_sequences reported explicitly.
- [ ] Test pre-existing output files/directories fail without overwriting
  their contents. A failing data source must leave no success report.
- [ ] Run `uv run pytest tests/test_workflows.py -q`; confirm red.
- [ ] Implement the application functions, instantiate(cfg.model), validated
  TrainingConfig and explicit dataset selection. Training optional validation
  uses official masks; evaluate on train requires the explicit diagnostic
  policy. Publish JSON/artifacts only after successful work using temporary
  staging inside their intended parent directory.
- [ ] Run the tests and each entry point with `--cfg job`; expect correct
  composed defaults and all smoke tests pass. Commit workflow files/tests.

### Task 6: ONNX export and isolated submission verification

**Files:** Create submission/__init__.py, submission/export.py,
submission/runtime.py, submission/check_runtime.py, submission/builder.py.
Complete scripts/build_submission/build_submission.py. Create
tests/test_export.py and tests/test_submission.py.

**Interfaces:** Produce `export_gru(model: GRUModel, output: Path) -> Path`,
`build_submission(artifact: Path, output: Path, *, project_root: Path)
-> dict[str, object]`, and `build_submission_from_config(cfg) -> dict`.
Generated runtime exposes no-argument PredictionModel.predict(data_point).

- [ ] Write exported-network tests for hidden_size=4/128, num_layers=1/2,
  one step and multiple sequential steps. Assert ONNX names/shapes match spec
  and predictions/state match PyTorch at rtol=1e-4, atol=1e-5.
- [ ] Write isolated archive callback tests: None on 0-98 after state updates,
  finite (2,) float32 on 99+, determinism, new-sequence reset, and rejection of
  out-of-order steps/nonfinite features. A rejected call must not advance state.
- [ ] Write tests with directories containing spaces, pre-existing ZIPs,
  injected invalid exports, forbidden archive members and archive size rejection.
  Assert temporary extraction is contained and failed builds publish no ZIP.
- [ ] Run `uv run pytest tests/test_export.py tests/test_submission.py -q`;
  confirm red, then implement export and the minimal independent runtime.
- [ ] Use the supported torch.onnx.export GRU path; explicitly select the
  exporter and opset after a narrow export probe on the locked PyTorch version.
  Do not change the model contract to match an exporter limitation.
- [ ] Write model deployment dimensions to metadata. Set ONNX Runtime threads
  to one; validate event order/features before calling inference and commit
  runtime state only on success. No training or Hydra imports in solution.py.
- [ ] Build in a TemporaryDirectory, validate ONNX, create exact ZIP members,
  extract and check through `sys.executable -I` in the temporary cwd. The
  copied check harness must not import hft; communicate inputs/results through
  files. Compare against the saved model on a causal probe and two resets.
- [ ] Record measured step throughput and numeric error; reject ZIP size
  greater than 20,000,000 bytes. Publish with exclusive output creation only
  after all checks pass. Do not claim full-test latency or Linux certification.
- [ ] Run deployment tests and prior suites; expect pass. Commit the builder.

### Task 7: Participant examples, documentation and end-to-end checks

**Files:** Create participants/nikita/notebooks/configs/model.yaml,
models/gru/v1.yaml, v2.yaml there; create tests/test_end_to_end.py. Update
README.md and participants/nikita/README.md. Create or update the participant's
correctly named CHANGELOG.md; preserve existing CHANGELONG.md. Add a concise
usage notebook example to the README instead of modifying analysis_baseline.

**Interfaces:** Consume public model/configuration/workflow APIs. The notebook
example shows compose, fit, save/load, iterate predictions and evaluate; it
collects NumPy predictions only for an explicitly selected small sequence.

- [ ] Write participant/shared composition tests: local presets override
  packaged groups, existing baseline config is unchanged, and Python imports
  work from the installed wheel with its YAML resources included.
- [ ] Write `test_train_validate_build_submission_roundtrip` using complete
  synthetic groups and a tiny GRU. Assert final extracted callback agrees
  with the loaded artifact and report includes the correct scoring row count.
- [ ] Run `uv run pytest tests/test_end_to_end.py -q`; confirm red until the
  examples are implemented, then run the complete test suite.
- [ ] Document root-relative paths, repeatable commands, parameter overrides,
  artifact/report formats, future adapter scope and the lack of a demonstrated
  improvement over the supplied baseline. Add date-stamped participant notes.
- [ ] If real data is available, run only a configured one-sequence training
  smoke test and one-sequence masked validation in ignored output directories.
  Report limits and runtime; never label this the full validation score.
- [ ] Run `uv sync --locked`, `uv run pytest -q`, `uv run ruff check .`,
  `uv run ruff format --check .`, and `git diff --check`. Record pre-existing
  failures separately; fix only failures introduced by this work.
- [ ] Review the branch against the approved spec and interfaces. Confirm
  unrelated AGENTS.md, Termins.md and participant changes were not staged.
  Commit the final documentation and tests, and report commands, evidence,
  limitations and remaining future adapters.

## Self-review and execution handoff

All approved first-stage requirements map to Tasks 1-7. Future adapters and
ensembles are explicitly deferred. The same type names/signatures are used
throughout; the five Review Focus cases each have an owning test task.

Recommended execution method: native, in this session, task-by-task. The tasks
depend heavily on each other's interfaces. Use executing-plans after the user
reviews this document and selects an execution method. Do not start product
implementation or dependency installation before that review.
