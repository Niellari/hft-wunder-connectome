# Baseline GRU Weighted Heads Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Deliver a self-contained Kaggle notebook that fine-tunes the original ONNX GRU for one weighted-MSE pass, compares two heads, and exports three submissions.

**Architecture:** A focused experiment script implements ONNX-to-PyTorch transfer, one-pass training, calibration and ZIP packaging while reusing `main` for the GRU architecture, Parquet sequence reader and official scorer. A notebook embeds the script and original ONNX so it can clone `main` at run time and execute in at most five code cells.

**Tech Stack:** Python 3.11, PyTorch, ONNX, ONNX Runtime, NumPy, SciPy, PyArrow, Jupyter notebook.

---

### Task 1: Transfer original weights

**Files:**
- Create: `participants/nikita/scripts/gru_baseline_weighted_heads.py`
- Create: `tests/test_gru_baseline_weighted_heads.py`

- [ ] Add a test that reads the supplied ONNX, maps ONNX `z,r,h` gates to PyTorch `r,z,n`, copies both bias halves and the linear head, then compares predictions and states over multiple steps.
- [ ] Implement `transfer_baseline(onnx_path: Path) -> GRUNetwork`; reject unexpected node and initializer shapes, verify `linear_before_reset=1`, and run ONNX-vs-PyTorch sequence comparison before training.
- [ ] Run `uv run pytest tests/test_gru_baseline_weighted_heads.py -q` and commit only these files.

### Task 2: One weighted-MSE pass

**Files:**
- Modify: `participants/nikita/scripts/gru_baseline_weighted_heads.py`
- Modify: `tests/test_gru_baseline_weighted_heads.py`

- [ ] Test `weighted_mse`: for each target `w=abs(clip(y,-2,2))` and `L=sum(w*(p-y)^2)/max(sum(w),1e-8)` on `need_prediction` rows; assert zero-weight rows contribute nothing.
- [ ] Implement one-pass training using `hft.data.SequenceDataset`, grouped complete sequences, truncated backpropagation, AdamW, CPU default, periodic atomic checkpoints with next sequence position and optimizer/RNG state, and exact resume without revisiting completed sequences.
- [ ] Test checkpoint resume on a tiny generated dataset; run focused pytest and commit.

### Task 3: Heads, evaluation and ZIPs

**Files:**
- Modify: `participants/nikita/scripts/gru_baseline_weighted_heads.py`
- Modify: `tests/test_gru_baseline_weighted_heads.py`

- [ ] Test disjoint deterministic validation split by sequence and the two heads `a*p+b` and `4*sigmoid(a*p+b)-2` against a small synthetic example.
- [ ] Cache raw predictions from the trained GRU, fit each head on discovery with the same weighted-MSE objective, score raw/linear/sigmoid on verification with `hft.utils.GlobalAccumulator`.
- [ ] Export trained GRU to ONNX and package three CPU streaming `solution.py` ZIPs; test each ZIP on sequential steps, sequence reset and bounded sigmoid output; compare ONNX and PyTorch output.
- [ ] Run focused pytest and commit.

### Task 4: Self-contained Kaggle notebook

**Files:**
- Create: `participants/nikita/notebooks/gru_baseline_weighted_heads.ipynb`
- Create: `participants/nikita/scripts/build_gru_baseline_weighted_heads_notebook.py`

- [ ] Generate at most five code cells: setup/clone main, transfer/verify, one-pass fit, head comparison, three ZIP links. Embed the original ONNX and experiment script, use Kaggle Secrets for the private repository, and auto-detect one data trio under `/kaggle/input`.
- [ ] Include a final substantive `## Вывод` Markdown cell that distinguishes local checks from Kaggle results.
- [ ] Validate notebook JSON, count cells, scan for secrets, compile every code cell, run local synthetic transfer/ZIP checks and commit.

### Task 5: Final verification

**Files:** All task files.

- [ ] Run `uv run pytest tests/test_gru_baseline_weighted_heads.py -q` and `git diff --check`.
- [ ] Confirm three ZIP names and all output paths in notebook; report that full 212M-row training has not run locally.
