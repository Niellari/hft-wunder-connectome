# DeepLOB feature_compile integration

Implemented off/compile/compile_cuda_graphs, default compile. CUDA training of full feature chunks only; original CPU, tail, validation and ONNX paths. Runtime selection persisted under resolved_config.runtime.feature_compile; legacy artifacts off. No format or dependency change.

Evidence: verification.json, task.diff, review.md and test logs. Full CPU run:385 passed/11 CUDA skipped; latest compile test file:29 passed/9 skipped. Final collection400:385 CPU and15 CUDA-only cases covered across recorded runs. No long training or new speed benchmark performed.

GPU runs use existing cu126 environment, OMP/MKL threads2 and TORCHINDUCTOR_COMPILE_THREADS=1; CPU runs use existing py311 CPU environment through uv. Production code does not change compiler thread settings globally.

Before snapshots and initial Git diff identify existing work. Only this task's incremental diff is in task.diff. Process ledger archived under process-evidence.
