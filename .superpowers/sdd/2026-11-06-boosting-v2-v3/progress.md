# SDD ledger — plan: docs/superpowers/plans/2026-11-06-boosting-v2-v3.md

Pre-flight: Tasks1→2 state/schema; 2→3 fitted parameters; 3→4 metadata; 4→5 workflow. Interfaces consistent.
Ruling: keep AK_research in place — explicit user preference and approved design — existing changes require baseline-relative review.
Ruling: skill shell helpers lack execute bit — equivalent task briefs and evidence recorded here without modifying skill permissions.
Ruling: do not commit mixed initial XGBoost changes — baseline files copied for incremental review — work remains local.
Task 1: in progress.

Baseline: native tests/test_boosting.py 57 passed in 31.24s.
Task 1: complete (local diff; feature tests RED missing API → 8 passed including legacy A192).
Task 2: complete (local diff; calibration/config RED → GREEN; combined calibration/config/native roundtrip 6 passed in 23.81s).
Task 3: complete (native width192 rejection RED → save/load/metadata corruption GREEN for both recipes).
Task 4: in progress (export split bound192 reproduced RED; generalized ONNX and deployment6, isolated check running).

Task 4: full native suite found B252 isolated validation TimeoutExpired at 60s under concurrent test load (74 other tests passed).
Ruling: new-recipe isolated build check budget 180s; legacy check remains 60s — bounded allowance for 80k feature callbacks, not a hidden-test runtime claim — costs up to 120s extra on a stalled check.
Task 4: prior standalone ZIP tests both passed (113.14s total); timeout regression pending rerun.
Task 5: workflow tests v1/v2/v3 and both CUDA smoke tests passed in native full run; only isolated budget failed.

Task 5: full-real-batch feature comparison found DETREND prefix vs local-window summation rounding differences. Added constant0.12345 regression: RED max delta0.0465; GREEN by keeping 513 prefix records, same archived sums and bounded memory. Seven feature regressions passed.

Task 4: complete (standalone extended ZIP tests pass; native rerun 77 passed in236.79s, no timeout after budget adjustment).
Task 5: review fix pass in progress.
Final review: no Critical; Important LEAD float32-before-argmax reproduced RED on smooth quadratic input, fixed candidate dtype; 10 feature tests GREEN.
Final review: Important timer omitted calibration; deterministic +30s calibration clock test RED both recipes, fixed start before calibration; full suites rerunning.
Final review: Important missing lifecycle coverage; test_fit_calibration_lifecycle_and_total_time covers changed validation, excluded train/calibration batches, same-instance fresh fit and retained independent predictor; verification pending.
Final: minor (deferred): constant_and_window_boundaries test only asserts finiteness/history size, not every internal buffer after20k. Independent full-real-batch feature reference and 80k ZIP/reset checks provide separate behavior evidence; extra structural assertions deferred.
Final: Ruling: pre-existing XGBoost/DeepLOB/dashboard diff remains outside incremental review — preserve initial work — defects in unrelated initial changes are not attributed to this task.
Final: Ruling: long-training quality remains a subsequent experiment — approved scope — smoke3round/64row artifacts must not be used as evaluated models.
Final: Ruling: hidden-test performance remains unverified — only local callback/RAM measurements available — hidden runtime may exceed budget.
Final: Ruling: reviewer pending native/v3 smoke now closed by77passed native rerun and both real ORT1.23.2 smokes; final rerun still required after review fixes — no completion claim until green.
Measurement correction: initial real smoke ru_maxrss can inherit parent's high RSS at fork. Final script uses /proc/self/status VmHWM and outputs a separate final report; prior ru_maxrss numbers are not claimed as runtime RAM.

Final: fixed LEAD candidate float32 tie behavior — test_b252_lead_rounds_candidates_before_selecting_lag RED→GREEN, native suite82/82 and main469passed/43skipped.
Final: fixed fit_seconds/history include calibration — deterministic30s-offset lifecycle regression RED→GREEN, suite82/82 and main469passed/43skipped.
Final: added planned fit lifecycle checks — changed validation/excluded train/calibration limit preserve hash; fresh fit changes calibration; independent predictor retains original calibration — both recipes passed full native suite.
Task 5: complete (native82passed352.98s; main469passed43skipped491.48s; real ORT1.23.2 ZIP both pass, Ruff check/format/diff check pass).
Coverage mapping: step/chunk/reset/causality consolidated in versioned feature tests; artifact test includes independent predictors and metadata corruption; workflow train/evaluate parameterized across v1/v2/v3; calibration lifecycle checks consolidated in one meaningful native scenario per recipe.
Status: implementation complete, kept local in AK_research according to approved scope. No push, merge, long training or registry results created. No commits because v1 foundation and unrelated changes are mixed in initial working tree; baseline workspace retained for review.
