# Fresh GRU128x2 experiment

Same architecture as the original baseline: two GRU128 layers and Linear2,
112 features,192258parameters. Fresh seed42; ordinary MSE; AdamW lr0.001,
weight_decay0; chunk256; group4; one full epoch10607batches on CUDA.

See launch-config.yaml and config.yaml for runtime and resolved settings;
source_snapshot contains the code used. train.log contains all progress.

Final epoch: mean online train MSE0.933367, full validation WP0.629764,
verification937 WP0.628655.
Best fixed-mini checkpoint: checkpoints/batch-0000010240 (mini50 WP0.660331).
On the original verification937: raw WP0.630405, calibrated WP0.631118.
Original baseline: raw0.616687, calibrated0.672204 on the same subset.
Mini-selection scores did not transfer to the larger subset at that level.

Native artifact and checkpoint weights remain raw. Post-hoc coefficients
are in best-mini-calibration-comparison.json and are not applied by load_model.
No pretrained weights were used for training. No core files were changed.
