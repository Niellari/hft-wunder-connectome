# Tail Weighted MSE Implementation Plan

> **For agentic workers:** Execute inline with test-first changes; do not delegate this task.

**Goal:** Add a reproducible Kaggle experiment with stronger loss weights when `|y| > 1`.

**Architecture:** Register `tail_weighted_mse` alongside the existing losses. Calculate both weighted objectives through one helper so single-device and distributed recurrent paths use identical weights. Pass the loss name from the participant notebook through the shared trainer wrapper.

**Tech Stack:** Python, PyTorch, pytest, Jupyter notebook JSON, Ruff.

---

### Task 1: Shared objective

**Files:** `tests/test_training_losses.py`, `src/hft/models/training.py`.

- [ ] Add a failing test with targets `[0, 0.5, 1, 1.5, 2, 4]`; expected weights are `[0, 0.5, 1, 2.25, 4, 4]`. Assert an exact two-target weighted mean and finite gradients.
- [ ] Run `pytest tests/test_training_losses.py -q` and confirm failure because the new name is not accepted.
- [ ] Add `tail_weighted_mse` to `TrainingConfig` validation and a helper `a = target.clamp(-2, 2).abs(); torch.where(a > 1, a.square(), a)`. Use it in `_compute_training_losses`, the recurrent denominator, and recurrent numerator. Preserve `weighted_mse` behavior.
- [ ] Run the focused loss tests and confirm they pass.

### Task 2: Kaggle entry point

**Files:** `tests/test_gru_baseline_shared.py`, `participants/nikita/scripts/gru_baseline_shared.py`, `participants/nikita/notebooks/gru_baseline_weighted_heads_shared.ipynb`.

- [ ] Add a failing wrapper test for `loss_name="tail_weighted_mse"` that checks the saved config and distinct manifest; verify the default manifest remains compatible.
- [ ] Run the wrapper test and confirm failure because `loss_name` is not accepted.
- [ ] Pass the selected loss through `train_one_pass`; add the loss name to its manifest only for a nondefault loss. Update the notebook to set `LOSS_NAME="tail_weighted_mse"`, choose a separate work directory, and use relative `FileLink` paths from `/kaggle/working`.
- [ ] Run the focused wrapper tests and parse every code cell as Python.

### Task 3: Documentation and release

**Files:** `README.md`, `CHANGELOG.md`, `participants/nikita/README.md`, `participants/nikita/CHANGELOG.md`.

- [ ] Document the new loss formula, old-loss compatibility, Kaggle example, and the fact that Kaggle quality is not yet measured.
- [ ] Run `pytest tests/test_training_losses.py tests/test_gru_baseline_shared.py -q`, Ruff on changed Python files, notebook syntax validation, and `git diff --check`.
- [ ] Commit only files from this task, push `codex/weighted-mse-training`, and verify the existing PR contains the commit.
