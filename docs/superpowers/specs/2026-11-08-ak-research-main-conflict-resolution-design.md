# AK_research and main conflict resolution

## Goal and scope

Make PR #14 (`AK_research` into `main`) mergeable while preserving the model research in `AK_research` and the training infrastructure already merged into `main` through PR #12. Do not merge PR #14 into `main` as part of this work.

At the inspected refs, `AK_research` is `6968343a`, `main` is `5802e031`, and their merge base is `33f4ffdb`. A trial merge reproduced conflicts in nine files: `CHANGELOG.md`, `docs/model_workflows.md`, `src/hft/configs/training/gpu.yaml`, `src/hft/evaluation/evaluator.py`, `src/hft/models/artifacts.py`, `src/hft/models/base.py`, `src/hft/models/deeplob.py`, `src/hft/models/training.py`, and `src/hft/scripts/workflows.py`.

## Integration approach

Merge `main` into a branch created from `AK_research`, resolve the conflicts there, verify the result, then fast-forward `AK_research` to the verified merge commit so PR #14 updates automatically. Recheck the remote heads before pushing and incorporate new commits if either branch advances. Do not rewrite published history.

Use the `main` implementation as the authority for the recurrent training lifecycle: `fresh`/`resume`/`finetune`, DDP, data loading and prefetch, validation cadence, checkpoint state, and optimizer/RNG restoration. Retain the `AK_research` model architectures, boosting family, frozen ONNX calibration, model registry, submission paths, vectorized features, and CUDA feature compilation. Integrate AK's deferred CUDA reporting into the shared recurrent helper without changing DDP's gradient synchronization or finite-update decisions.

In `DeepLOBModel.fit_batch`, keep the AK feature compilation adapter around the model's feature branch, but call the active execution network from `main` so the DDP wrapper remains in the forward path. Apply the adapter only while the group is processed and restore the original feature function afterward. A compile failure may disable compilation for the current fit; CUDA out-of-memory remains an error.

Keep `main`'s recurrent format-4 checkpoint writer and its optimizer/RNG payload for new checkpoints. The reader must continue loading existing AK model artifacts and legacy AK epoch checkpoints, including their old `resume` payload when present. Preserve the separate AK formats for boosting and frozen ONNX. Reject incompatible checkpoint state explicitly rather than silently resetting the optimizer.

Combine evaluation paths so GPU validation and checkpoint comparisons from `main` coexist with AK's calibration and boosting evaluation. Keep `main`'s DDP workflow and rank-zero artifact writing; dispatch boosting through its own training config and keep AK's runtime `feature_compile` override when loading DeepLOB.

Leave `training=gpu` from `main` available as it is. Add `training=research_gpu` for the AK single-GPU recipe (`batch_size=4`, `chunk_length=256`, loader workers disabled). Keep `training=ddp` as a separate preset. Document that the research preset is a starting point, not a speed guarantee after integration.

Merge the changelog and workflow documentation without dropping either branch's substantive entries. Preserve the full original model registry and weight files.

## Verification and delivery

Before publishing, verify that no conflict markers or unmerged paths remain, run targeted tests for recurrent training, DDP, checkpoint compatibility, DeepLOB compilation, boosting, calibration, and artifact loading, then run the available full CPU suite and Ruff checks. Use a two-process CPU/Gloo test for distributed behavior. Check that the result remains a descendant of the inspected `AK_research` and `main` heads. Push only the verified fast-forward update to `AK_research`, then confirm GitHub reports PR #14 as mergeable.

The previous 64-batch Kaggle result (AK 39.0 seconds, PR #12 44.0 seconds on one T4) is a baseline for a later hardware check, not evidence for the merged code. A one- and two-T4 Kaggle benchmark and quality check remain necessary before claiming GPU performance or merging PR #14.

## Alternatives considered

- Rebasing 19 AK commits onto `main` would replay conflicts across multiple commits and rewrite the published branch history.
- Rebuilding AK features from `main` in a new PR would leave PR #14 unresolved and complicate provenance of registered model artifacts.
