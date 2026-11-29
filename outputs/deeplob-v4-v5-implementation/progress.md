# Execution ledger — docs/superpowers/plans/2026-11-05-deeplob-v4-v5-features.md
Preflight: tasks1/2 share branch methods and packed state; task3 uses unchanged fit/export signatures. Checked against approved design.
Ruling: execute in current AK_research checkout and do not commit — explicit user preference and prior promise override worktree/commit defaults.
Ruling: user explicitly approved design and requested implementation; plan is an execution breakdown of that design, no additional plan handoff pause.
Tasks1/2: RED14missing-feature failures; GREEN14passed; expanded targeted suite99passed (includes export/training/configuration),137known export warnings.
Initial baseline:253passed,1failed test_train_validate_evaluate_commands; failure was relative PYTHONPATH=src after subprocess chdir to tempdir. Corrected launch to absolute PYTHONPATH; no product patch. Full changed suite running.
Preparation: v3/v4/v5 trained on real train batch43601, seed42; artifacts+autonomous ZIP built. All100000 real-event derivatives bit-exact to independent NumPy oracle. All7 runtime states matched PyTorch on five256-event real prefixes. No quality evaluation.
Final review: no Critical/Important findings. Deferred minors: strengthen frozen schema-order regression and frozen legacy-key expectations; present schemas independently matched approved design and legacy source manually inspected.
Review declined judgments: performance/RSS left to benchmark; predictive quality and platform limit require separate full training/server run; full suite left to root verification.
Full suite Python3.14:277passed,1failed (test_train_validate_evaluate_commands),177export warnings. After absolute PYTHONPATH correction, failure is Hydra LazyCompletionHelp incompatible with Python3.14 argparse, before model invocation. Ruling: verify on submission Python3.11 in separate environment, no unrelated CLI product patch.
Manual legacy comparison against actual HEAD source: v1/v2/v3 state_dict keys,31-event outputs and every state bit-exact with same weights (closes immediate review concern, frozen regression fixture still deferred).
Task3 complete: full suite on Python3.11.18 passed278/278,177ONNX deprecation/tracer warnings;361.11s. Tests/test_workflows.py CLI scenario passes. Environment versions frozen in environment-py311.txt. No Python3.14 compatibility claim; initial failures preserved in logs.

Tasks4/5 complete: five paired repetitions per variant, fresh-process RSS, delivered ZIP parity on Python3.11. v4 +32.6234%, v5 +41.3043%; full results in results.json. Scoped ruff check/format and git diff --check pass. All implementation plan steps complete. No commits/push/PR; working tree preserved.
