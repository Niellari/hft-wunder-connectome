# GRU continuation for two additional epochs

Resume the previous low-LR phase epoch-end checkpoint batch-0000010607,
restoring weights, AdamW accumulators and RNG. The existing shared loop runs
phase epochs 2 and 3 (two additional full passes, each 10607 training batches).
Learning rate 0.0001, weighted MSE, group size 32, chunk length 256 are unchanged.
The identical source snapshot is preserved locally; no core files are edited.

Fixed 50-batch mini-validation and checkpoint saving every 1024 training batches.
Select the mini-validation winner from new checkpoints and the previous winner.
Then measure raw and calibrated WP on the same 937 verification batches, fitting
calibration on the other 936. This repeatedly used validation is not a fresh holdout.
Training loss logs remain ordinary MSE; gradients optimize weighted MSE.

Launch through existing uv and CUDA Python: run.py. The launch-config.yaml records
all paths and overrides. Status files and train/analysis logs remain local.
No submission is built automatically. Model inference artifact remains raw.
