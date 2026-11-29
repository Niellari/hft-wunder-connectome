# GRU128x2 weighted MSE, group32

Fresh seed42, two GRU128 layers + Linear2,112 inputs,192258parameters.
One full training epoch10607batches, weighted MSE, AdamW lr0.001,
chunk256, group32. Other settings match the group4 weighted-MSE control.
The experimental weighted loss comes from the DeepLOB experiment snapshot;
current shared core training code was not changed by this experiment.

Training epoch:6m29s vs14m43s for group4 (2.27x).
Whole workflow including validation/verification:9m09s vs17m22s (1.90x).
Epoch-end verification937 WP0.652069 vs0.627778 for group4.
Best fixed-mini checkpoint:batch9216, mini50 WP0.687381.
Best checkpoint on verification937:raw WP0.657636, calibrated WP0.657607.
The raw network was selected; native artifact and submission contain raw weights.
The original calibrated baseline remains higher at0.672204.

launch-config.yaml and config.yaml record settings; source_snapshot records
training code. select_best.py publishes a portable raw native artifact.
experiment-summary.json and best-mini-calibration-comparison.json contain
full results. Model selection used mini-validation; verification is a subset
of the official validation already used during project experiments.

Deployment check: standalone Python3.11/ORT1.23.2 warmup/order/reset checks pass on80k events. Strict long-sequence prediction allclose1e-5 fails: maximum CUDA-vs-ORT error9.41e-5, real-batch WP difference1.08e-6. Float64 diagnostic suggests expected recurrent rounding differences. Full validation CPU ORT score has not been recomputed. See numerical-comparison.json and official-check-report.json.
