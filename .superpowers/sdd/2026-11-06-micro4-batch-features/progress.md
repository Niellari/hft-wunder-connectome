# SDD ledger — plan: docs/superpowers/plans/2026-11-06-micro4-batch-features.md
Pre-flight: Task 2 consumes Task 1 transform/state API; Task 3 documents measured results. Signatures consistent.
Ruling: reuse AK_research per existing user preference; preserve staged index exactly and defer commits until explicitly packaging changes.
Task 1: in progress. RED: 3 failed/4 passed; old transform invokes forbidden per-row update. Implemented initial NumPy batch path; checking exact numerical/state parity.
Task 1: initial GREEN 7 passed; exact dense-PCA and mixed-state tests. Added strided-input parameter coverage during review.
Task 2: real 2x20k batches bitwise feature/state/subsequent-step/native prediction/WP parity passed; timing repetitions in progress.
Ruling: batched singleton-dimension matmul matches original vector matmul exactly on dense unit and real calibrated inputs; no fallback needed on verified NumPy/backend.
Task 3: fresh read-only review dispatched per executing-plans; no staged changes touched.
Task 1: complete. Initial broad suite 20 passed; after review fix focused suite 17 passed, including 6 warm/strided combinations, 4 invalid cases, overflow failure parity, and existing reference tests.
Review: one P2 (finite inputs overflowing generated features) reproduced RED and fixed by deferred state commit plus exceptional stepper replay. Reviewer rechecked: no remaining findings, 17 passed.
Task 2: re-running timing and broad compatibility after the review fix; earlier full real-data parity and >4x pipeline speedup confirmed.
Task 2: complete. Final real-batch features/state/predictions/WP parity; 3 timing repetitions after review fix: features 5.118x, pipeline 4.695x. Report saved.
Task 3: complete. Final targeted suite 24 passed, Ruff and whitespace checks passed, reviewer clean after P2 fix, documentation updated, initial staged index preserved byte-for-byte. Commits/push deferred per scope and preserved index.
