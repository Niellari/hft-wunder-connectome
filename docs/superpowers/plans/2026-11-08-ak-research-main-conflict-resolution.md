# AK_research into main conflict resolution implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Resolve the conflicts in PR #14 while retaining AK model features and the DDP/checkpoint training runtime already in `main`.

**Architecture:** Merge `origin/main` into the isolated `codex/resolve-pr14` branch, which starts at `AK_research` plus the approved design. Reconcile each conflicted module by preserving the main training lifecycle and AK model-specific behavior. After verification, fast-forward the remote `AK_research` branch so PR #14 updates without changing its head branch or rewriting history.

**Tech Stack:** Python 3.11+, PyTorch, Hydra/OmegaConf, pytest, Ruff, Git.

---

### Task 1: Reproduce and inventory the merge

**Files:** No source edits.

- [ ] Fetch `main` and `AK_research`; verify the remote refs still match or are descendants of `5802e031` and `6968343a`.
- [ ] Run `git merge --no-commit --no-ff origin/main` in `/Users/n.r.samoylov/Documents/ChatGPT/WunderFund/wunder-connectome-ak-pr14`.
- [ ] Record `git diff --name-only --diff-filter=U` and inspect all conflict blocks before editing. Expected from the trial merge: nine unmerged paths listed in the approved design.

### Task 2: Reconcile configuration and documentation

**Files:** `src/hft/configs/training/gpu.yaml`, `src/hft/configs/training/research_gpu.yaml`, `CHANGELOG.md`, `docs/model_workflows.md`.

- [ ] Keep `main`'s `training=gpu` values and add `training=research_gpu` with `defaults: [gpu, _self_]`, `batch_size: 4`, `chunk_length: 256`, and `loader.num_workers: 0`.
- [ ] Combine the substantive dated changelog entries from both sides, removing Git markers and duplicate text.
- [ ] Combine workflow instructions so AK model recipes and `main`'s DDP/checkpoint controls are both documented; state that DDP requires `torchrun` and that `research_gpu` is a single-GPU recipe.
- [ ] Verify both presets compose with `uv run python -m hft.scripts.train.train --cfg job` and `training=research_gpu`; check the resulting group, chunk, and worker values.

### Task 3: Reconcile model and evaluation adapters

**Files:** `src/hft/models/base.py`, `src/hft/models/deeplob.py`, `src/hft/evaluation/evaluator.py`, `src/hft/scripts/workflows.py`.

- [ ] Preserve `main`'s `_training_payload`, `_execution_network`, GPU validation, checkpoint comparison, DDP rank-zero writer, and probe flow.
- [ ] Preserve AK's DeepLOB feature compiler, calibration functions, boosting dispatch, frozen ONNX path, and registry workflows.
- [ ] Add a focused test in `tests/test_deeplob_compile.py` that observes the execution-network forward while the feature adapter is installed; run it before implementation and confirm it fails because the merged method still calls the raw network.
- [ ] Update `DeepLOBModel.fit_batch` to install the feature adapter around `fit_recurrent_batch(getattr(self, "_execution_network", self.network), ...)`, then restore the adapter in `finally`; run the focused test to green.
- [ ] Add a workflow integration test that invokes AK boosting without constructing recurrent `TrainingConfig`, then a test that a loaded DeepLOB retains the requested compile override; run both red then green.
- [ ] Run `tests/test_device_evaluation.py`, `tests/test_deeplob_compile.py`, `tests/test_boosting.py`, and `tests/test_workflows.py`.

### Task 4: Reconcile checkpoint and recurrent training

**Files:** `src/hft/models/artifacts.py`, `src/hft/models/training.py`, `tests/test_artifacts.py`, `tests/test_checkpoints.py`, `tests/test_distributed_training.py`, `tests/test_training_performance.py`.

- [ ] Keep `main`'s `TrainingConfig`, `TrainingState`, `DistributedRuntime`, prepared data groups, skip/retry behavior, and optimizer/RNG payload as the writer for new checkpoints.
- [ ] Keep AK's boosted and frozen ONNX artifact dispatch and registered-model metadata. In the recurrent loader, recognize AK's old `weights.resume` payload only for matching legacy epoch checkpoints; reject invalid or incomplete payloads with a clear error.
- [ ] Add a test that constructs an AK-format checkpoint with `weights.resume`, loads it through the merged reader, and continues one optimizer update. Run red before implementing the compatibility path, then green.
- [ ] Add a CPU-testable test for a deferred-statistics flush helper: three tensor observations must reach `TrainingStatistics` in order with their exact counts and norm values. Run it red before adding the helper, then green. Use the helper in the CUDA reporting path and add a CUDA-conditional parity test for independent predictions and unchanged optimizer-update count; record that CUDA test as unrun when no GPU is available.
- [ ] Run `tests/test_training_stages.py`, `tests/test_training_stability.py`, `tests/test_distributed_training.py`, `tests/test_training_performance.py`, `tests/test_artifacts.py`, and `tests/test_checkpoints.py`.

### Task 5: Verify the integrated tree

**Files:** Only targeted tests or docs needed to fix a demonstrated integration failure.

- [ ] Confirm `git diff --name-only --diff-filter=U` is empty and `rg -n '^(<<<<<<<|=======|>>>>>>>)'` has no matches in tracked text files.
- [ ] Run `git diff --check`, `uv run pytest -q`, `uv run ruff check` on changed Python files, and `uv run ruff format --check` on changed Python files. Set `UV_CACHE_DIR=/private/tmp/uv-cache` if the default cache is sandboxed.
- [ ] Run or confirm the existing two-process CPU/Gloo test. Record CUDA/NCCL and Kaggle checks as unrun if no GPU is available locally.
- [ ] Review the diff against the approved design and confirm AK model-registry weights and submission ZIPs remain unchanged.

### Task 6: Publish and verify PR #14

**Files:** No new source edits.

- [ ] Commit only the reviewed conflict resolution and test changes in the isolated branch.
- [ ] Confirm `origin/AK_research` still points to the expected parent; fetch and re-integrate if it advanced.
- [ ] Push a fast-forward update from `codex/resolve-pr14` to `AK_research`; do not force-push or merge PR #14.
- [ ] Fetch PR #14 from GitHub and confirm `mergeable: true` with the new head SHA. Report remaining CI or hardware checks separately.
