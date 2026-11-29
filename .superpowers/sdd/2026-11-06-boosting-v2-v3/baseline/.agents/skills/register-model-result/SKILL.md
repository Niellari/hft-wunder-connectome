---
name: register-model-result
description: Use when adding a trained model or its local or test-system score, execution time, or peak RAM to this project's model registry and HTML dashboard, including later additions or corrections to a result.
---

# Register model result

Use the repository's checked command to bind each reported result to exact stored weights and regenerate `model_registry/index.html`. Read `model_registry/README.md` for request fields and command examples. Work from the repository root through `uv`; follow its AGENTS.md and preserve unrelated changes.

## Choose the trained instance

Read `model_registry/models/*/metadata.yaml` and run:

```sh
uv run python -m hft.scripts.workflows registry validate
```

An architecture name such as “DeepLOB v3” can refer to several trained instances. Match an explicit instance ID, or compare the supplied artifact's weights and metadata to registered checksums. If several instances fit, ask which weights produced the result before writing. A model family or preset alone is insufficient identity.

For a new instance, accept either a complete submission ZIP (`solution.py`, `model.onnx`, `deployment.json`) or a source directory containing `weights.pt` and `metadata.yaml`. Obtain the existing model preset, registration author and an available result. A test-system result alone is sufficient; local score and PyTorch checkpoints are optional. The CLI stores the exact submitted ZIP with its embedded ONNX weights. A family name with no actual weights in either format cannot be registered. Use existing artifact metadata for available config, seed and provenance. Leave unknown training commit empty rather than filling it with the current commit.

## Prepare the result

Identify whether measurements came from local evaluation or the competition test system. For local results require protocol and data description; for reported time distinguish complete evaluation from inference alone. Preserve given values and source. Score is Global WP in [-1,1]; time is seconds; peak RAM is runtime memory, not weight-file size. Missing measurements remain unknown. Accept MB directly or pass `--ram-unit MiB` for automatic conversion; do not guess a unit omitted by the user.

Test-system results can be partial and can be added without a ZIP; the dashboard marks a missing archive. If supplied, attach the exact ZIP and reference its ID. The association is user-reported unless separately established; a ZIP checksum proves file identity, not inference equivalence.

For a report import, use `--report`, explicit protocol/data context, and a matching artifact. Importing a report does not measure peak RAM. Do not silently treat its elapsed evaluation time as pure inference time.

Choose a new evaluation ID for a new check. To fill missing fields in an existing check, use its ID and `--mode supplement --reason ...`; to replace an existing value, use `--mode correct --reason ...`. Ask when it is unclear whether the user describes a new check or updates an old one. Same request and ID are idempotent.

## Execute and verify

Example: an existing instance receives a test-system result, with RAM originally in MiB:

```sh
uv run python -m hft.scripts.workflows registry evaluate \
  --id deeplob-v3-run-001 --evaluation-id test-001 \
  --source test_system --score 0.44 --execution-seconds 120 \
  --peak-ram 350 --ram-unit MiB --author researcher
uv run python -m hft.scripts.workflows registry validate
```

For registration use `registry register --artifact <ZIP-or-directory> --request <yaml>` as documented. For a ZIP with a test-system result set `evaluation.source: test_system`; do not require a local score or fabricate training configuration. Pass `--author user` when the user supplied the result but their registration name is unknown; this is reporter attribution, not the model-training author. Every mutation rebuilds the HTML. If data were saved but dashboard rebuild failed, resolve the stated cause and run `registry build`; do not invent another model ID to retry.

Return the instance/evaluation IDs, recorded metrics with units and source, and a link to the dashboard. Explain remaining unknown fields. This skill's scope is registration: training, benchmarking, submission upload, commit and push require their own user request. The command does not perform them.
