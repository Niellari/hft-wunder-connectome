# DeepLOB Hybrid Vectorization Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Внедрить согласованный гибридный расчёт производных DeepLOB.

**Architecture:** Дополнить существующий `_CausalFeatureBranch` двумя приватными
методами и маршрутизацией по длине чанка. Исходный одношаговый путь сохранить;
лаговые признаки и EMA для T>1 вычислять векторизованно, без изменения state_dict.

**Tech Stack:** PyTorch, NumPy, pytest, ONNX, uv; новые зависимости не нужны.

**Spec:** docs/superpowers/specs/2026-11-05-deeplob-hybrid-vectorization-design.md

## Global Constraints

- Существующие локальные изменения и полный запуск не менять.
- Схемы 48/94, вход 112, упаковка состояния и артефакты прежние.
- Один шаг использует исходный расчёт и экспортирует прежний ONNX.
- Продолжать в AK_research согласно предпочтению пользователя; без нового worktree.
- Коммиты, push и merge не входят в запрос; оставить проверенный локальный diff.

## Review Focus

- Pure EMA / pure delta схемы с пустой второй группой: правильные формы и история.
- Короткие чанки <16 и T=1 между длинными: не терять доступную историю.
- Большие постоянные значения после reset: не создавать искусственные изменения.
- История разных батчей независима при смешанном способе обработки.
- ONNX трассирует только исходную одношаговую ветку, без нового состояния.

### Task 1: Hybrid features and compatibility

**Files:** Modify src/hft/models/deeplob.py, tests/test_deeplob_features.py,
docs/model_workflows.md, CHANGELOG.md. Add tests to tests/test_deeplob_training.py
only if existing artifact/resume coverage leaves a contract gap.
Local evidence: outputs/deeplob-v4-hybrid-integration-20261105/.

**Interfaces:** Existing features(features:[B,T,112], state:[B,1,1,S]) returns
([B,T,F],[B,1,1,S]); private helpers have the same inputs/results.

- [x] Save source snapshots, baseline v4/v5 ONNX and checkpoint references;
  run baseline DeepLOB tests. Expected: all pass before changing behavior.
- [x] Add AAA operation-growth test (T=512 count <3× T=64 count), mixed-chunk
  oracle tests including pure EMA/delta; run operation test first.
  Expected RED: original sequential calculation exceeds growth bound.
- [x] Implement `_features_sequential` (unchanged old body), `_features_chunk`
  (lag gather + stable EMA scan), and route T=1 to the former. Expected:
  new tests pass, existing exact chunk-vs-full assertions need documented
  FP32 tolerance rtol=1e-5/atol=1e-6; single-step exact checks stay exact.
- [x] Run feature, training, export and resume tests; actual old artifact and
  epoch-checkpoint continuation; compare ONNX bytes to baseline. Expected:
  identical ONNX v4/v5, old AdamW restored and step increases, all tests pass.
- [x] Document behavior and numerical limits; run full CPU suite, relevant CUDA
  checks, scoped Ruff and diff check. Expected: no failures.
- [x] Independent final review of this change only; resolve important findings
  with RED→GREEN tests and preserve evidence. Leave changes uncommitted.

## Execution record

Completed. Native execution per current user request; design scope is approved.
Baseline: 57 passed; new operation-growth tests RED 2→GREEN. CPU verification:
138 passed/3 CUDA skipped in the targeted shard, 215 passed in the remaining
shard; all 3 CUDA cases separately passed. Collection: 356 cases, disjoint full
coverage verified by `outputs/deeplob-v4-hybrid-integration-20261105/verify_evidence.py`.
Ruff check/format and git diff check passed. ONNX v4/v5 byte-identical to
before-change exports; old v4 epoch checkpoint resumed AdamW 79→158.
Independent review: no findings; 144 additional equivalence cases passed.
Initial snapshot-discovery mistake fixed by .py.snapshot extension; invalid run
excluded. Skill helper's non-executable subscript invoked through bash without
changing skill files. Work remains uncommitted as scoped; baseline..HEAD range
is intentionally empty, verified implementation.diff records the working tree.
Evidence and ledger archived under outputs/deeplob-v4-hybrid-integration-20261105/.
