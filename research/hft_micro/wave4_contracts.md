# HFT MICRO Combined Wave 3 Completion and Wave 4 Contracts

All modules add to unchanged F2 (660 columns), reset state at each `seq_ix`,
and are fit only on deterministic contiguous prefixes of the 512 train-role
sequences. Supervised rows remain the fixed 1,024 rows per sequence; all dev
rows after warm-up are scored. No selection, holdout, or Stage 0 reserve data
is read.

## T06

Eight train-IQR-standardized bid/ask and price-like/volume-like group medians
are differenced causally. At windows 64 and 256, each channel emits normalized
permutation entropy (stable tie ordering), nonzero sign-change rate, longest
same-sign run, and five-bin entropy. Bin cut-points are train quantiles.
Prefix-count windows and monotone deques give O(T) work at fixed dimension;
the implementation is checked on zero, tie, partial-window and prefix cases.
Output: 64 columns.

## T04

Four causal channels (instrument x price/volume) feed depth-2 piecewise-linear
path signatures at windows 64 and 256. `T04_SIGNATURE` emits first-order sums,
ordered second-order integrals and six antisymmetric areas per window;
`T04_LEADLAG` applies the fixed one-step lead/lag embedding then emits its 28
antisymmetric components per window. Both use incremental add/remove signature
algebra. `T04_CONTROL` emits causal first-order, squared-mean and product
statistics. Outputs: 52, 56 and 24 columns, respectively. They describe an
anonymous temporal representation, not reconstructed market events.

## T07

`T07_KERNELS` uses a seed-42 bank of 64 three-channel causal nine-tap filters,
weights in {-1,0,+1}, L2 normalization and dilations 1/4/16/64. The 75th
percentile activation thresholds are train-only. Every filter emits causal
64-step PPV and mean pooling. `T07_CONTROL` replaces filters with 64 fixed
train-thresholded current-time random projections, preserving output count and
pooling. Outputs: 128 columns each. Offline replay and prefix invariance are
tested; this is an adaptation of ROCKET/MiniRocket, not a reproduction.

## T08

From the four causal channels, deterministic, label-free train-only candidate
windows select eight medoid motifs each at lengths 16 and 32 via separate
k-means clusters. Candidate concentration is bounded and motif selection uses
only train statistics. For every motif, causal normalized distance to the most
recent matching window is pooled as a 128-step rolling minimum and its age.
`T08_SHUFFLED` fixes a seed-42 temporal permutation per selected motif, with
the same values, dimensions and pooling. Outputs: 32 columns each. Fixed-size
window calculations and monotone minimum queues are linear in sequence length.
