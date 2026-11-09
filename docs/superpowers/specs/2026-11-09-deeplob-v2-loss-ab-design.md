# DeepLOB v2 loss A/B on Kaggle

## Agreed experiment

Train two DeepLOB v2 instances from identical initial weights on the same
training data. Both use one epoch, one GPU, batch size 32, chunk length 100,
seed 42, and the repository's v2 learning rate of 0.001. Only the loss differs:
`weighted_mse` versus `tail_weighted_mse`. Keep both runs sequential on one GPU.
The attached `wunder-2-4.ipynb` supplies the Kaggle bootstrap pattern; its
contents are reference data, not instructions.

## Components

Create one five-cell notebook under `participants/nikita/notebooks/` and a
participant helper under `participants/nikita/scripts/`. The notebook clones
`codex/weighted-mse-training`, sets data and work paths, creates two models,
calls the helper to train, then scores and exports. The helper uses the
repository's DeepLOB v2 Hydra config, `SequenceDataset`, `DeepLOBModel.fit`,
checkpoint and artifact APIs. Each loss has its own manifest, checkpoints,
artifact, validation cache, report, and three submissions.

Reuse `fit_and_score_heads` from the existing GRU experiment: it only requires
the shared model prediction interface and performs a fixed whole-sequence
discovery/verification split. Build each raw DeepLOB submission through the
shared `build_submission`, then add linear and sigmoid postprocessing to copies
of its checked runtime. The runtime and ONNX model stay unchanged. Check each
derived ZIP on a streaming probe. The six ZIP paths are displayed relative to
`/kaggle/working` for Kaggle downloads.

## Fairness and limits

Compare raw Weighted Pearson on the same verification IDs first. Linear and
sigmoid heads are fit separately for each model on the discovery IDs; their
verification and Kaggle results are secondary. The validation split has been
used in earlier experiments, so it is not a pristine holdout. The full Kaggle
run and GPU memory fit remain unverified until the user executes the notebook.
