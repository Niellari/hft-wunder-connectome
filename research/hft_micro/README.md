# HFT MICRO EDA

`run_train_eda.py` is a bounded-memory diagnostic EDA. It reads complete
row-groups one at a time and selects a deterministic sample only from the
`train` role in the shared fixed split. It does not materialize a new dataset.

Example from the repository root:

```powershell
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:MPLCONFIGDIR = 'outputs/hft_micro/mplconfig'
.venv\Scripts\python.exe research/hft_micro/run_train_eda.py `
  --data C:\absolute\path\to\train.parquet `
  --split C:\absolute\path\to\outputs\local\splits\train-v1.json `
  --output C:\absolute\path\to\outputs\hft_micro\eda_train_v2
```

The positive target offsets in the report are diagnostics for temporal
structure only. They must not become causal model features.

Outputs are ignored local artifacts: `summary.json`, `top_feature_target.json`,
and four PNG figures. The report in `EDA_REPORT.md` describes one measured
256-batch sample, not an official validation result.

## Preliminary causal baselines

`run_baselines.py` compares regularized linear baselines and a compact MLP on
a deterministic 256-sequence train prefix and the same fixed 64-sequence
selection subset. It reads complete row groups only, saves a compact ID
manifest and prediction files, and uses HFT CORE's `GlobalAccumulator` for
the exact local global weighted Pearson calculation. The time features at
lags 1, 4, 16 and 64 use values strictly earlier than the row being predicted.
The protected holdout is not evaluated.
