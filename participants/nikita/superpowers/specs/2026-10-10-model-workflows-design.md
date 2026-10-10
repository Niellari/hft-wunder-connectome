# Model training, evaluation and submission workflows

Date: 2026-10-10
Status: approved by the user on 2026-10-10; implementation plan pending review.

## Purpose and first delivery

Provide one public model contract for notebook experiments and repeatable
Hydra-driven commands: train, validate, evaluate and build_submission.
The first delivery implements the contract, bounded-memory data loading,
a trainable PyTorch GRU, persistence, global competition scoring and an
independent ONNX submission. It includes participant configuration examples
and documentation. It does not claim to reproduce the training procedure or
score of the inference-only competition baseline.

Later deliveries add LSTM, tsai, CatBoost, XGBoost, LightGBM and ensembles.
Their contract and configuration placement are specified here, but their
implementations and optional dependencies are outside the first delivery.
There will be no placeholder adapters presented as working models.

## Existing project and boundaries

- Preserve public exports and scoring behavior in hft.utils.
- Keep solution.py under src/hft; do not introduce a repository-root
  solution.py, baseline/ directory or cli/ directory.
- Retain the original baseline wrapper for existing users; generated
  submissions use a separate runtime template.
- Implement common code under src/hft and common configurations inside the
  installed package. Common code never imports participants or assumes Nikita.
- Participant examples live under participants/nikita/notebooks/configs/.
  All relative data/artifact paths resolve against an explicit repository root.
- Use uv and update pyproject.toml and uv.lock together for dependencies.
- Work on a thematic branch. Preserve unrelated user changes, including the
  current AGENTS.md edits and participant changelog. Common changes are intended
  for a PR; pushing or merging is not part of this specification.

## Model interfaces

BaseModel is an abstract class with the following contract:

- fit(train_data, *, val_data=None, training): trains this instance and returns
  self. Training is a validated configuration object. val_data is optional
  and is not used for gradient updates or fitted preprocessing.
- predict(data): returns an iterator of PredictionBatch objects, one per
  sequence, in source order. Each batch contains seq_ix, ordered step indices
  and a finite float32 prediction array of shape (N, 2). It includes warm-up
  outputs for analysis. The iterator does not collect the entire dataset.
- save(path): saves a complete inference artifact into a new directory.
- load(path): concrete-class classmethod restoring a trained model.
- create_predictor(): returns a fresh independent BasePredictor with reset
  state. Different predictors must not share mutable sequence state.

BasePredictor has reset() and predict_step(features). The latter accepts 112
finite float32-compatible features with shape (112,), updates its state, and
returns two finite float32 values in [t0, t1] order. It never sees targets,
scoring masks or seq_ix as model features.

BaseModel.predict provides the common sequence iteration/reset behavior;
concrete models supply their predictor. A separately named load_model(path)
dispatches using a versioned manifest and an explicit supported-model mapping.
It does not import arbitrary class paths from an artifact.

Evaluation is external to the model. ONNX export is a capability of the GRU
adapter rather than an abstract requirement imposed on every future adapter.

## Data source

SequenceDataset is a re-iterable source backed by Parquet row groups. It reads
one group at a time, projects named columns in the official FEATURE_COLUMNS
order, and validates the competition sequence contract. It supports an explicit
maximum number of complete sequences for development runs and reports that
limit in results. It never interprets seq_ix as chronological order.

SequenceBatch contains:

- seq_ix and step indices 0 through 19,999;
- features: float32 (20_000, 112);
- targets: optional float32 (20_000, 2);
- need_prediction: bool (20_000,);
- is_scored: optional bool (20_000,).

Target-free datasets are supported for inference. fit requires targets.
Evaluation requires targets and a valid scoring mask. For train diagnostics
without is_scored, an explicit scoring policy selects need_prediction; it must
not silently substitute for validation scoring.

Validation normally uses its embedded is_scored. An optional external mask is
joined by (seq_ix, step_in_seq); duplicates, missing keys, inconsistent embedded
masks and warm-up selection are errors. No positional mask alignment is assumed.

Missing features, duplicate sequence identifiers, malformed steps, wrong
sequence lengths, invalid warm-up flags and nonfinite required values fail
with useful errors before producing an evaluation report.

## First model: GRU

GRUModel wraps a torch.nn.GRU configured with batch_first=True and a learned
Linear(hidden_size, 2) head. Defaults: 112 inputs, 128 hidden units, two layers,
dropout 0. These defaults resemble the baseline architecture; the implementation
does not load baseline ONNX weights or infer its undisclosed training objective.

Training uses AdamW and raw-target MSE as an initial experiment objective.
MSE is recorded separately from the competition metric. Targets and model
outputs are not clipped during training; clipping belongs to scoring.

Train by truncated backpropagation through time: process consecutive chunks
inside each sequence, carry hidden state into the next chunk and detach it at
each optimizer boundary. Reset state only at the beginning of each sequence.
Warm-up steps contribute to state, but not to training loss. Unscored flags do
not prevent state updates. The first version uses one sequence at a time,
with configurable chunk length, gradient clipping and epoch count. No full
212-million-row NumPy allocation is permitted.

Training configuration controls device, learning rate, weight decay, epochs,
chunk length, gradient clipping, seed and development sequence limits. CPU is
the portable default; requested unavailable accelerators fail clearly.

fit optionally evaluates val_data after each epoch. Select and restore the
best checkpoint by global weighted_pearson; without validation keep final
weights. Record epoch losses and metrics. Early stopping and optimizer-resume
support are deferred; the first saved format is an inference artifact.

Inference uses evaluation mode with gradients disabled. Sequence prediction
must match repeated predict_step calls within documented numeric tolerances.
Prediction must not change fitted weights or retain state across sequences.

## Evaluation workflows

Use the existing GlobalAccumulator for official metric arithmetic. The scoring
mask is need_prediction AND is_scored. Compute one clipped weighted Pearson
per target across all selected rows and average those two correlations. Never
average per-sequence scores. Invalid required predictions fail even on rows
that are not selected for scoring.

The evaluator accepts any BaseModel and consumes sequence prediction batches
without collecting all predictions. Its report includes t0, t1,
weighted_pearson, sequence/selected-row counts, dataset split, configured limits,
artifact identity and elapsed inference time. JSON output paths are configured.

validate is a convenient command for an artifact on configured validation data.
evaluate uses the same evaluator on an explicitly selected labeled split.
The distinction is command intent and dataset configuration, not two separate
metric implementations. Hidden contest test labels are not accessible locally.

## Persistence

An artifact directory contains manifest.json, resolved_config.yaml and
model.pt. The manifest includes format version, supported model kind,
architecture parameters, feature order, target order, training seed and files.
model.pt contains a CPU state_dict, not a pickled whole model object.

load checks manifest version, feature/target order, supported kind and tensor
compatibility. It reconstructs the network, loads weights and sets evaluation
mode. Checkpoint loading uses the weights-only option where supported by the
project's pinned PyTorch version. Artifacts do not require training data.
Existing nonempty output directories are refused rather than overwritten.

## Submission export and builder

Export the GRU's single-step forward operation with features (1, 1, 112) and
hidden (num_layers, 1, hidden_size). Outputs are prediction (1, 1, 2) and
next_hidden of matching hidden shape. Preserve explicit names, dtype and
state semantics; run ONNX validation and numerical comparison after export.

The archive contains solution.py at its root, model.onnx and deployment
metadata. Its no-argument PredictionModel loads paths relative to __file__,
uses ONNX Runtime CPU with one thread, checks event order, resets at seq_ix
changes, and processes warm-up before returning None. Required rows return a
finite float32 array of shape (2,). It has no dependency on the installed hft
package, participant code, Hydra, tsai or the training environment.

The builder extracts the candidate archive to a temporary directory and runs
its callback in a separate process with no repository package path. Compare
it with the saved PyTorch model on multiple steps and sequence resets, check
determinism and archive contents, and reject archives over 20,000,000 bytes.
Only publish the configured output ZIP after these checks pass; refuse an
existing output file. Do not include datasets, caches or training checkpoints.

Target environment: Linux Python 3.11, 1 vCPU, 16 GB RAM, no internet and
60 minutes for the entire hidden test. A local smoke test does not certify the
full runtime budget or Linux compatibility. Report measured step throughput
and explicitly separate local verification from those unverified conditions.

## Configuration and commands

Shared configurations are installed under hft/configs/ with workflow.yaml,
data/, training/ and models/gru/v1.yaml and v2.yaml. v2 is a genuine alternative
configuration, not an implied improvement. Hydra uses explicit packages to
place the selected model under cfg.model, such as models/gru@model: v1.

Participant model.yaml loads shared groups via a pkg://hft.configs search path;
participant-local models/gru/v1.yaml and v2.yaml can override shared presets.
The examples demonstrate notebook composition using initialize_config_dir and
compose with a resolved configuration directory. They do not install packages
inside notebooks. Core scripts accept Hydra's external config path/name options
and never refer to a particular participant.

Shared scripts remain module entry points:

- python -m hft.scripts.train.train
- python -m hft.scripts.validate.validate
- python -m hft.scripts.evaluate.evaluate
- python -m hft.scripts.build_submission.build_submission

No cli/ directory is introduced. Hydra's working-directory changes are
disabled. Relative paths use the explicit project_root configuration; common
commands use their original invocation directory as its default and document
running from the repository root. Notebook composition passes the resolved
repository root explicitly.

Future models/lstm, models/tsai, models/catboost, models/xgboost and
models/lightgbm groups follow the same selection convention. Stacking presets
live under models/stacking and compose base model configs into named members,
plus a meta_model. Ensemble implementations live under hft/ensembles and
implement BaseModel; different members may use different causal data views.

Stacking training must use out-of-fold predictions with splits by complete
seq_ix. It aligns predictions by sequence and step keys, keeps official
validation out of meta-model training, and refits base models on train before
deployment. Averaging does not require a trained meta-model. These are future
design constraints, not features promised by the first implementation.

## Verification and acceptance

Use synthetic fixtures and narrowly bounded real-data checks:

1. Sequence loading preserves official feature order and enforces lengths,
   step order, reset boundaries and scoring-mask alignment.
2. Training on a small deterministic synthetic task changes weights and
   improves loss; warm-up rows are excluded from loss but affect state.
3. Carry/detach behavior across training chunks is checked independently of
   inference and no state crosses sequence boundaries.
4. Batch prediction equals repeated step inference, including independent
   predictor instances and resets.
5. Save/load preserves predictions; malformed/incompatible artifacts fail.
6. Streaming global scoring equals the existing in-memory weighted_pearson
   reference on multiple sequences with different target means and masks.
7. Shared and participant Hydra configs compose correctly, parameters can be
   overridden, and notebook composition works independently of notebook cwd.
8. Exported ONNX and extracted submission predictions match the saved model
   within float32 tolerances; warm-up, ordering and deterministic resets work.
9. A short train -> save -> load -> validate -> build -> extracted callback
   smoke test succeeds, with bounded memory and no hidden full-data training.
10. Run repository lint/format checks. Record pre-existing failures separately
    rather than fixing unrelated code to hide them.

Document artifact formats, commands, first-stage limitations and notebook
usage. Update participant README and correctly named CHANGELOG.md only for
participant configuration examples; do not rename the user's existing
CHANGELONG.md as an unrelated cleanup.

## Design review checklist

- Scope separates the working first delivery from future adapters/ensembles.
- Interfaces distinguish fitted models, streaming results and mutable runtime.
- Training loss and official evaluation metric are separate and explicit.
- Warm-up, causal context and reset semantics are defined for all workflows.
- Data, configuration and artifacts do not create participant dependencies.
- Submission validation is independent of local package imports.
- No full-data score, speed guarantee or baseline training reproduction is
  promised without the corresponding measured evidence.
