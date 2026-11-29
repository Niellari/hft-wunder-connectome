# SDD ledger — plan: docs/superpowers/plans/2026-11-05-deeplob-hybrid-vectorization.md

Task 1: in progress. BASE b696396. Native execution; own edits limited to
deeplob feature branch, feature tests, agreed documentation and local evidence.
Existing optimizer-resume/registry/workflow edits are outside this task.
User approval: current request explicitly adopts the hybrid, original streaming
path and compatibility; design records this approved scope, no new choices.
Worktree: reuse AK_research per existing user preference. No commits requested.

Baseline: 57 DeepLOB feature/training/export tests passed in 41.02s.
Original ONNX v4/v5 and old epoch checkpoint captured before core changes.
RED: 2 operation-growth tests failed, counts [1490,11794] for T=64/512.
Implementation first run: 23 feature tests passed, 2 expected exact chunk-equality
assertions failed at <=5.96e-8. Applied the design's rtol=1e-5/atol=1e-6 to these
chunk comparisons; exact repeated-forward/reset assertions remain exact.

Compatibility: old v4/v5 artifacts export byte-identical ONNX; isolated v4 ZIP
passed. Existing epoch checkpoint resumed on real data GPU, AdamW79→158,
next_epoch3; original checkpoint/weights remain unchanged.
Final independent review (hybrid_vectorization_review, read-only): no Critical,
Important or Minor findings. Reviewer additionally ran144 small CPU equivalence
cases across schemas, partial histories and chunk lengths; maximum error2.384e-7.
Full CPU coverage is executed as disjoint shards to avoid repeating already-run
tests: targeted six files plus all remaining files; collection verifies coverage.

Targeted suite:138 passed,3 CUDA skipped in202.26s.
Harness correction: a before-change test snapshot was named test_*.py under
outputs/, which root pytest discovered. This caused import mismatch in collection
and4 snapshot Hydra config failures in the remaining shard. Interrupted that
invalid shard, renamed snapshot to .py.snapshot, and restricted the remaining
run to tests/. This does not change core behavior or the successful targeted run.
Task 1: complete (commits b696396..b696396, tests: /home/andrey/.cache/connectome-v4-py311/bin/python outputs/deeplob-v4-hybrid-integration-20261105/verify_evidence.py → VERIFIED: 353 CPU + 3 CUDA; 356 collected cases covered; ONNX v4/v5 identical; AdamW79->158)

Final: complete.353 CPU+3 CUDA verified,356 cases covered. Ruff/diff checks passed.
Final review:no findings. No rulings or deferred minors. Branch AK_research retained; no commits/push/merge.
Empty commit range intentional; immutable implementation.diff represents the tested working tree.
Skill helper launched via bash for its non-executable child; no skill files changed.
