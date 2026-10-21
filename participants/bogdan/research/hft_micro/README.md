# HFT MICRO research (compatibility index)

The participant-owned canonical navigation, individual-run registry and generated
results are now in [participants/bogdan](../../participants/bogdan/README.md).
This directory preserves original report and runner paths for reproducibility;
it is not a second registry or a separate active research area.

HFT MICRO evaluates causal feature families and compact CatBoost baselines on
fixed, sequence-disjoint local protocols. The canonical machine-readable record
is the [experiment registry](../experiment_registry/records.jsonl); this page
is navigation, not a cross-protocol leaderboard.

| Series | Protocol | Best result | Main conclusion | Code | Report |
|---|---|---:|---|---|---|
| Feature Matrix v2 | 128 train / 32 dev seq, seed 42 | F2 CatBoost: 0.312812 | Causal F2 was the useful feature family | `run_feature_matrix.py` | [report](FEATURE_MATRIX_V2_REPORT.md) |
| F2 scaling | 512/1,024 B protocol | D: 0.368923 | More rows help; D-B interval crosses zero | `run_f2_scaling.py` | [report](F2_SCALING_REPORT.md) |
| Wave 1 | F2-B, 32 dev seq | S02: 0.370373 | Point gains remain bootstrap-inconclusive | `run_wave1.py` | [report](report_wave1.md) |
| Wave 2 | F2-B, 32 dev seq | E04 control: 0.370756 | Controls prevent a causal feature claim | `run_wave2.py` | [report](report_wave2.md) |
| Wave 3 | F2-B, 32 dev seq | shuffled control: 0.369344 | Far-history proposals were not established | `run_wave3.py` | [report](report_wave3.md) |
| Wave 4 | F2-B, 32 dev seq | shuffled motif: 0.364764 | No confirmed gain above F2-B | `run_wave4_combined.py` | [report](report_wave4.md) |

All listed model series use exact Global Weighted Pearson, independent saved-
prediction rescore and causal, sequence-local transforms. Selection and
protected holdout are not part of these comparisons. See
[VALIDATION_CONTRACT.md](VALIDATION_CONTRACT.md) before comparing results.

To reproduce a published series, use the corresponding `run_*.py`, its report
and manifest paths; local `train.parquet`, ignored model weights and prediction
artifacts are required and are not distributed through Git. Wave 5 sources are
intentionally not published here because they are active and incomplete.
