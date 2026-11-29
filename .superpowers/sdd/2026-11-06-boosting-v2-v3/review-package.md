# Review package
Read approved spec docs/superpowers/specs/2026-11-06-boosting-v2-v3-design.md and plan docs/superpowers/plans/2026-11-06-boosting-v2-v3.md.
Review ONLY this task's incremental.diff relative to baseline/ snapshots, not git HEAD diff: current branch has unrelated uncommitted XGBoost/DeepLOB changes from earlier work.
Implementation extends existing XGBoost to B252/MICRO4B, train-only calibration, native/deployment6, legacy5 preserved, standalone NumPy state.
See progress.md for Ruling lines and evidence. No code/task commits were made due to mixed initial files.
Tests: initial full main suite 464 passed/39 skipped; native initial 74 pass/1 B252 builder timeout at60s, now bounded180s for new recipes. Native final rerun and complete-real-batch ONNX1.23.2 smoke are pending. Targeted latest schema/frozen/feature/detrend regressions 10 passed.
Full real train-batch features B252 independently matched pinned reference after DETREND prefix arithmetic fix (maxabsolute3.8e-6, allclose atol1e-6 rtol1e-5).
Reference formulas are tests/boosting_reference.py, pinned commits described there. Selected copied reference functions are intentionally independent of product.

## Review Focus
- Bad metadata shape/type/NaN/recipe/hash must reject.
- Fresh fit and independent predictors must not share calibration/history.
- Short history/constant/window-boundary/reset features must match pinned formulas.
- Legacy native/deployment5 A192 must still work.
- Calibration must consume selected train only, not validation or all raw train resident in RAM.

Read-only. Report Critical/Important/Minor with concrete paths/lines and evidence, and every behavior you declined to judge with reason. No subagents. Judge reasonable user expectations as well as spec. Do not change files, index, HEAD, branches or environments.
