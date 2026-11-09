# DeepLOB v2 Loss A/B Implementation Plan

> **For agentic workers:** Implement inline with test-first changes; this task does not call for delegation.

**Goal:** Deliver a five-cell Kaggle notebook comparing DeepLOB v2 under two weighted losses with three submissions per model.

**Architecture:** Keep all training in the shared `DeepLOBModel.fit` path. Add participant orchestration for matching initial weights, safe independent artifacts, reused head calibration, and checked DeepLOB submission variants.

**Tech Stack:** Python, PyTorch, Hydra/OmegaConf, ONNX Runtime, pytest, Jupyter JSON.

---

### Task 1: Participant training helper

**Files:** `participants/nikita/scripts/deeplob_v2_loss_ab.py`, `tests/test_deeplob_v2_loss_ab.py`.

- [ ] Write a failing test proving two v2 models have identical initial tensors and distinct objects.
- [ ] Run the test and confirm the missing helper causes failure.
- [ ] Implement v2 construction via `compose_notebook_config` and Hydra `instantiate`, seeding each model identically.
- [ ] Write a failing test that one loss saves a matching config, manifest, and artifact through shared `model.fit`.
- [ ] Implement one-pass training with separate per-loss work directories and checkpoint resume.
- [ ] Run the focused training tests.

### Task 2: Heads and submission ZIPs

**Files:** `participants/nikita/scripts/deeplob_v2_loss_ab.py`, `tests/test_deeplob_v2_loss_ab.py`.

- [ ] Write a failing export test for raw/linear/sigmoid ZIPs from one fitted DeepLOB model.
- [ ] Build raw ZIP with `hft.submission.builder.build_submission`; append a small output transform to its runtime for each calibrated head, then package and verify streaming outputs.
- [ ] Reuse `fit_and_score_heads` for disjoint validation scoring and run the focused export test.

### Task 3: Notebook and documentation

**Files:** `participants/nikita/notebooks/deeplob_v2_loss_ab_shared.ipynb`, `participants/nikita/README.md`, `participants/nikita/CHANGELOG.md`.

- [ ] Create five code cells: repo bootstrap, Kaggle paths/config, matched models, sequential shared training, validation plus six ZIP links. Include a truthful Markdown conclusion.
- [ ] Verify cell syntax, v2 config, path isolation, and relative Kaggle links.
- [ ] Run focused pytest, Ruff, and `git diff --check`; commit and push to `codex/weighted-mse-training`, then verify PR #16 head.
