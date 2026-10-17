# Participant validation contract

Use the project metric exactly: target-wise clipped weighted Pearson, then the
mean of t0 and t1 global aggregates. Score only rows allowed after sequence
warm-up; never mix sequence-disjoint partitions. The published Waves 1–4 use
the F2-B protocol: 512 train sequences × 1,024 fixed rows, a fixed 32-sequence
dev partition, seed 42, target-specific CatBoost and saved-prediction independent
rescore. It is exploratory dev evidence: selection, protected holdout and the
official mask were not read.

The executable shared contract remains
[`research/hft_micro/VALIDATION_CONTRACT.md`](../../../research/hft_micro/VALIDATION_CONTRACT.md).
