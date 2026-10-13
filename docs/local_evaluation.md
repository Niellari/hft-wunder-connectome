# Локальная оценка

`train.parquet` не содержит официальной `is_scored` mask. Поэтому локальный
контур никогда не называет результат official validation: он считает ту же
Global Weighted Pearson из `METRIC.md` для обоих targets, с clipping `[-2, 2]`,
весами `abs(clipped target)`, float64-агрегацией и warm-up 0–98, но выбирает
все строки `need_prediction`.

## Фиксированный split

Создайте один локальный split, не перезаписывая существующий файл:

```python
from hft.evaluation import create_local_split

split = create_local_split(
    "data/train.parquet", "outputs/local/splits/train-v1.json", seed=20261013
)
```

То же действие доступно через общий CLI:

```powershell
uv run python -m hft.scripts.local_evaluate create-split `
  --data data/train.parquet --output outputs/local/splits/train-v1.json
```

Split назначает целые независимые батчи в `train` (80%), `selection` (10%) и
`holdout` (10%) по стабильному хешу `seed:seq_ix`. Списки идентификаторов,
метаданные источника и seed сохраняются в JSON. `selection` используют для
обычного выбора модели; `holdout` не используют для повторного подбора или
стэкинга до финального сравнения. Идентификаторы `seq_ix` намеренно не служат
признаком или временным порядком: по документации соревнования они shuffled.

## Общий контракт эксперимента

Каждый исполнитель использует тот же JSON split и запускает модель на одной
роли через `evaluate_local_run`. Результат записывается только в новую папку:

```python
from hft.evaluation import evaluate_local_run, load_local_split

split = load_local_split("outputs/local/splits/train-v1.json", "data/train.parquet")
report = evaluate_local_run(
    model,
    "data/train.parquet",
    split,
    role="selection",
    output_dir="outputs/local/runs/micro-v1-selection",
    model_metadata={"kind": "micro", "seed": 42, "config": "..."},
)
```

Для сохранённого GRU-артефакта общий CLI оценивает одну из защищённых ролей:

```powershell
uv run python -m hft.scripts.local_evaluate run `
  --data data/train.parquet --split outputs/local/splits/train-v1.json `
  --role selection --artifact artifacts/model-v1 --output outputs/local/runs/model-v1-selection
```

The runner saves `metrics.json`, `manifest.json`, and one compressed NPZ per
batch containing `seq_ix`, scored step positions, targets and predictions.
This enables error analysis and ensembles without rerunning inference. Outputs
are ignored by Git and existing run directories are never overwritten.

`CallbackModel(factory)` adapts a competition-style `PredictionModel` callback,
including the warm-up return contract and state resets already implemented by
the callback. It is suitable for evaluating the supplied ONNX baseline.

Use `load_callback_factory("data/baseline/solution.py")` with `CallbackModel`
for its score, and `benchmark_callback(factory, dataset)` for a CPU-one-thread
sequential timing probe. The benchmark includes callback, state and DataPoint
overhead, extrapolates to the documented 1,873 test batches and reports whether
that extrapolation fits the 60-minute limit. It is still a local estimate, not
a Linux scorer measurement.

## Limits

This protocol prevents train/evaluation batch overlap but cannot prove absence
of temporal dependence between independently generated batches: the dataset
does not expose chronological ordering, and `seq_ix` is explicitly shuffled.
It is a reproducible model-comparison protocol, not a substitute for the absent
official validation set and its scoring mask.
