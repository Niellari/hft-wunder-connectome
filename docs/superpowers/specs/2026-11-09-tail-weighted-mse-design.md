# Tail weighted MSE for GRU experiments

## Decision

Add `tail_weighted_mse` as a third `TrainingConfig.loss.name`. Keep `mse` and
`weighted_mse` unchanged. For each target let `a = abs(clamp(y, -2, 2))` and
choose `w = a` for `a <= 1`, otherwise `w = a**2`. Continue to minimize the
weighted mean of `(prediction - y)**2` separately for each target, then average
the two target losses. Do not change the official Weighted Pearson evaluator or
the target values used in the residual.

## Integration

Use one shared target-weight helper in the standalone loss calculation and the
recurrent trainer, including its distributed denominator. Expose the new loss
through the participant Kaggle wrapper. The wrapper keeps `weighted_mse` as its
default and preserves existing manifests for that default; new-loss runs use a
different work directory. The five-cell notebook selects the new loss explicitly
and creates a separate work directory. Its download links use paths relative to
`/kaggle/working`.

## Experiment and limits

Start from the same baseline ONNX weights and keep seed, data, learning rate,
batch size, chunk length, and one-epoch schedule fixed. Compare `raw` Weighted
Pearson on the same validation split before comparing calibrated submissions.
The existing `weighted_mse` run is the control. Kaggle score and the effect of
the new objective are unknown until the new model is trained and submitted.

## Verification

Test the piecewise weights at 0, 0.5, 1, 1.5, 2, and above 2; finite gradients
when one target has zero total weight; the recurrent trainer's actual objective;
loss-name validation; and checkpoint compatibility. Run focused tests, lint,
and notebook syntax validation before pushing to the existing PR branch.
