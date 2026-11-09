# Alfa Connectome: ML competition by Wunder Fund

## Реестр моделей

[HTML-дашборд](model_registry/index.html) показывает зарегистрированные модели,
локальные и тестовые score, время выполнения и пиковую RAM. Для каждого
экземпляра сохраняются точные веса, конфиг и история проверок в обычном Git.
Дашборд открывается локально без сервера.

Для добавления используйте проектный навык `$register-model-result` или
[команды регистрации](model_registry/README.md). Проверка и пересборка:

```sh
uv run python -m hft.scripts.workflows registry validate
uv run python -m hft.scripts.workflows registry build
```

## Обучение и оценка моделей в `hft`

CUDA-обучение GRU и DeepLOB переносит статистику и предсказания на CPU после
каждой группы батчей; подробнее в
[инструкции по отчётности](docs/model_workflows.md#отчётность-при-обучении-на-cuda).

Для DeepLOB способ расчёта дополнительных признаков на CUDA задаёт
`model.feature_compile`: `off`, `compile` (по умолчанию), `compile_cuda_graphs`.
Настройка и продолжение обучения описаны в
[инструкции по моделям](docs/model_workflows.md#компиляция-дополнительных-признаков).

Пресет DeepLOB `v6` добавляет к v5 прямую MLP-ветку от входа LSTM к прогнозу.
Устройство и выбор пресета описаны в
[инструкции v6](docs/model_workflows.md#прямой-путь-к-прогнозу-v6).

GRU `v3` использует готовый baseline ONNX и отдельную калибровку по discovery.
Команда, возобновление и сравнение на verification описаны в
[инструкции GRU v3](docs/model_workflows.md#gru-v3-калибровка-baseline).

GRU `v4` — обученная с нуля GRU128×2 с weighted MSE и дообучением с меньшим
learning rate, без калибровки. Лучшие веса, submission и локальный результат
хранятся в [реестре GRU v4](model_registry/models/gru-v4-weighted-mse-20261106/metadata.yaml).
Выбор пресета и рецепт описаны в [инструкции GRU v4](docs/model_workflows.md#gru-v4-обучение-с-нуля).

Общий trainer принимает `training.loss.name=mse`, `weighted_mse` или
`tail_weighted_mse`. В новом варианте при `a=abs(clip(y,-2,2))` вес равен
`a` для `a<=1` и `a²` для `a>1`; прежние режимы сохраняют своё поведение.
[Kaggle-пример](participants/nikita/notebooks/gru_baseline_weighted_heads_shared.ipynb)
дообучает baseline GRU с выбранным loss через общий `GRUModel.fit`.

Реализован общий контракт `BaseModel`: `fit`, потоковый `predict`, `save`,
`load`, `create_predictor`. Первый адаптер  — обучаемая PyTorch GRU.
Пошаговый предиктор хранит собственную память и сбрасывает её между `seq_ix`.
Семейство XGBoost включает A-192, B-252 и MICRO4 B; CPU/CUDA-обучение
использует отдельный Python 3.12. [Конфиги и команды](docs/model_workflows.md#семейство-бустингов-xgboost).

Из корня репозитория:

```sh
uv sync --locked
uv run python -m hft.scripts.train.train data.max_sequences=1
uv run python -m hft.scripts.validate.validate data.max_sequences=1
uv run python -m hft.scripts.evaluate.evaluate data.max_sequences=1
uv run python -m hft.scripts.build_submission.build_submission
```

Скрипты используют `data/train.parquet` и `data/valid.parquet`; пути можно
переопределить в Hydra. Для `validate` и `evaluate` укажите разные
`outputs.report`, если запускаете оба: существующие файлы не перезаписываются.
`data.max_sequences=1` ограничивает запуск одной полной последовательностью.
Без этого параметра обучение и оценка используют весь выбранный датасет.

Один батч — одна полная последовательность `seq_ix` из 20 000 строк.
GRU выводит прогресс каждые 5 полных батчей: loss, Weighted
Pearson по t0/t1, максимальную норму градиентов до clipping, долю шагов
с clipping и общее время `fit`. Частоту задаёт `training.log_every_sequences`;
значение `0` отключает вывод. В конце эпохи показываются итоги train и validation.

Сборщик создаёт ZIP с автономным `solution.py`, ONNX-моделью и метаданными,
затем проверяет архив в отдельном процессе. Проверка на Windows не доказывает
соблюдение времени полного скрытого теста или совместимость с Linux.

Контракты, конфиги, команды и пример ноутбука:
[работа с моделями](docs/model_workflows.md).

Predict `t0` and `t1`, two indicators of future price movements of instrument
`i0`, from the L11 book-feature representation, trade and additional features.

## Data

Each input has 112 float32 features: two 52-feature book/trade groups
(`i0`, `i1`) and eight additional columns (`a0` through `a7`).
For each instrument, L11 denotes 11 price-like and 11 volume-like features
on each side of the book, bid and ask, plus the separate trade features.
The complete column order is in [Data overview](docs/data_overview.md).

| Dataset | Sequences | Rows |
|---|---:|---:|
| Train | 10,607 | 212,140,000 |
| Validation | 1,873 | 37,460,000 |

Every sequence has 20,000 rows. Steps 0–98 are warm-up; predictions are
required at steps 99–19,999. Process rows in order and reset state between
sequences.

## Metric: Global WP

The metric is **Global Weighted Pearson correlation (WP)**, using weights
`abs(clipped target)`
on rows selected by `need_prediction AND is_scored`. Compute it separately
for each target over all selected rows in the evaluated dataset, then average
the two target scores. On the selected rows, both targets and
predictions are clipped to `[-2.0, 2.0]`, and weights use the clipped targets.
Higher is better.

The validation mask is provided for local scoring. The test mask is hidden.
See [METRIC.md](METRIC.md) for the full scoring reference.

## Files

- `datasets/train.parquet`: labeled training sequences.
- `datasets/valid.parquet`: labeled validation sequences with `is_scored`.
- `datasets/valid_mask.parquet`: the validation mask as a separate table.
- `src/hft/utils.py`: callback types, input-column definitions and official scoring.
- `METRIC.md`: scoring specification and reference functions.
- `src/hft/solution.py`: original inference-only baseline wrapper; its ONNX weights are external.
- `docs/`: competition website documentation.

## Baseline

The competition starterpack reports **0.617052 WP** for its vanilla GRU
baseline on complete validation. That score has not been reproduced here.
Its original wrapper is preserved in `src/hft/solution.py`; it expects external
`baseline.onnx` beside the wrapper. This repository does not bundle the
starterpack weights or submission ZIP. The new trainable GRU is a separate
implementation; its training procedure and score do not reproduce that baseline.

## Submission

Provide `solution.py` with `PredictionModel()` and `predict(data_point)`.
The callback receives the sequence identifier, step, `need_prediction` and
the current 112-feature vector. Return `None` during warm-up and two finite
predictions in `[t0, t1]` order on every required row.

Package the solution and its required model files in one ZIP, with
`solution.py` at the root. See [Quick Start](docs/quick_start.md) and
[Submission guide](docs/submission_guide.md).

## Execution limits

- **CPU:** 1 vCPU; CPU inference only, no GPU.
- **RAM:** 16 GB.
- **Time:** 60 minutes for the entire test set.
- **Submission size:** at most 20 MB for the uploaded ZIP.

The environment is Linux with Python 3.11, local SSD storage and no internet
access.

## Установка

Требуются Python 3.11+ и uv. Выполните в корне репозитория:

```powershell
uv sync --locked
```

## Разработка

```powershell
uv run ruff check .
uv run ruff format .
```

Добавляйте зависимости через `uv add <package>` и сохраняйте изменения
`pyproject.toml` и `uv.lock` вместе в Git.

## Изучай Roadmap

Обучение, продолжение из checkpoint, дообучение с новым learning rate,
GPU validation и запуск на двух GPU описаны в [Model workflows](docs/model_workflows.md).
[Справочник параметров обучения](docs/training_parameters.md) объясняет значения и режимы.
Привязка изменений к модулям и проверкам: [Training changes](docs/training_changes.md).
