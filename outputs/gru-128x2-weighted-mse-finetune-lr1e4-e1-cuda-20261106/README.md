# GRU fine-tuning experiment

Starts from the previous run best-mini-artifact (checkpoint 9216), retaining its
network weights. Uses the identical saved hft source with weighted MSE, GPU,
32 batches per group, chunk length 256, and learning rate 0.0001 for one complete
additional pass over 10607 training batches. AdamW is initialized afresh.
A local initialization hook in train.py retains pretrained parameters while the
existing common training loop owns optimizer, validation and checkpoint handling.
No shared core files or public contracts are changed.

Fixed mini-validation: 50 batches every 1024 training batches, including initial
weights. Select by this score, then compare raw and calibrated results on the
original 937 verification batches (calibration fitted on the other 936).
These validation data have already been used in earlier experiments.
The inference artifact remains raw; affine coefficients are analysis-only.

Run with the existing CUDA environment through uv: train.py launch-config.yaml,
then select_best.py, then compare_calibration.py --artifact best-mini-artifact
--output best-mini-calibration-comparison.json (use absolute paths).
Status is recorded in status.json; logs are in train.log and analysis.log.

Completed: selected checkpoint 9216 has verification WP 0.666947 raw and
0.666368 calibrated. Final epoch raw verification WP 0.667040; full validation
WP 0.668038. Previous best raw verification WP 0.657636. All verification
comparisons use the same 937 batches. Calibration fitted on the other 936.
Raw selected model is retained; new submission has not been built or checked.
Training workflow 527.24 seconds, best-model calibration analysis 100.54 seconds.
The analysis completion guard was corrected after a status mismatch stopped
postprocessing; training weights were unaffected and training was not rerun.
