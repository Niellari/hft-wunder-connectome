# HFT validation contract

- Train and dev use whole, independent `seq_ix`; split identity is immutable.
- Features are causal, reset between sequences and cannot read future rows.
- Protected holdout is never used for development or selection.
- Report exact global, clipped, target-weighted Pearson plus t0/t1; do not
  average per-sequence correlations.
- Compare only identical protocol and row-aligned prediction sets.
- Independently rescore saved predictions before calling a result verified.
- Preserve predictions, configuration, fitted preprocessing and provenance.
- Label smoke tests, local dev results and independent confirmations distinctly.
