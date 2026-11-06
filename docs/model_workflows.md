# Обучение, оценка и сборка модели

Вся воспроизводимая логика находится в `src/hft`. Эксперимент выбирает конфиг,
данные и seed, но не содержит собственной копии модели или метрики.

## Общий контракт

- один батч — одна независимая `seq_ix`;
- строки внутри батча обрабатываются в порядке `step_in_seq`;
- состояние причинной модели сбрасывается между батчами;
- шаги warm-up обновляют состояние, но не входят в loss и оценку;
- official validation использует `need_prediction & is_scored`;
- Global Weighted Pearson считается после объединения выбранных строк, а не как
  среднее корреляций отдельных последовательностей.

`SequenceDataset` читает по одной полной последовательности. `BaseModel.predict`
возвращает поток `PredictionBatch`, поэтому весь набор не нужно держать в памяти.
Порядок входных признаков сохраняется в метаданных артефакта.

## Конфигурации

Общие Hydra-конфиги лежат в `src/hft/configs`:

```text
workflow.yaml
data/connectome.yaml
training/{default,gpu,boosting}.yaml
models/gru/*.yaml
models/deeplob/*.yaml
models/boosting/*.yaml
```

Версия модели содержит только отличия от базового конфига. Итоговую композицию
можно посмотреть без запуска:

```sh
uv run python -m hft.scripts.train.train --cfg job
```

Все относительные пути считаются от `project_root`, а не от текущей директории.

## Быстрая проверка

Перед полным запуском используется одна настоящая последовательность и тот же код:

```sh
uv sync --locked
uv run python -m hft.scripts.train.train \
  data.max_sequences=1 outputs.artifact=artifacts/smoke
uv run python -m hft.scripts.validate.validate \
  data.max_sequences=1 outputs.artifact=artifacts/smoke \
  outputs.report=outputs/smoke-valid.json
```

`data.max_sequences=1` проверяет путь выполнения, но не даёт сопоставимую оценку
качества. Для подтверждённого результата ограничение снимают, а запись добавляют в
`experiments/runs.jsonl` вместе с протоколом, split, seed и хэшем конфига.

## Модели

### GRU и DeepLOB

Обе модели обучаются причинно соседними фрагментами одной последовательности.
Скрытое состояние переносится между фрагментами и отсоединяется от старого графа;
между `seq_ix` оно сбрасывается. Доступны checkpoint и точное продолжение обучения
при наличии состояния оптимизатора и RNG.

Выбор DeepLOB вместо GRU:

```sh
uv run python -m hft.scripts.train.train \
  '~models/gru@model' '+models/deeplob@model=v3'
```

### XGBoost

Boosting использует причинные рецепты A-192, B-252 или MICRO4 B. Поддерживаются
обычный squared error и competition-weighted objective. Схема признаков и её хэш
обязательны; перестановка столбцов считается несовместимой моделью.

```sh
uv run python -m hft.scripts.train.train \
  '~models/gru@model' '+models/boosting@model=v1' training=boosting
```

Опциональные зависимости для Optuna/LightGBM:

```sh
uv sync --locked --group boosting
```

## Артефакты и submission

Сохранение модели публикует новый каталог атомарно и не перезаписывает непустой
артефакт. Метаданные содержат архитектуру, точный порядок признаков, историю,
конфиг и сведения о validation. Тяжёлые веса и прогнозы не коммитятся.

Сборка submission:

```sh
uv run python -m hft.scripts.build_submission.build_submission \
  outputs.artifact=artifacts/run-01 \
  outputs.submission=outputs/run-01.zip
```

Для нейросетей сборщик экспортирует ONNX и сравнивает его с PyTorch. Для boosting
сохраняются нативная модель и автономный runtime. ZIP проверяется в изолированной
директории: состав, warm-up, сброс состояния, конечность прогнозов и лимит размера.

## Что считать завершённым экспериментом

1. Конфиг и код находятся в Git.
2. Smoke проходит тем же кодом, что полный запуск.
3. Split, маска и порядок признаков зафиксированы.
4. Метрика рассчитана на заявленном протоколе.
5. Существенный запуск записан одной строкой в `experiments/runs.jsonl`.
6. Нужные веса сохранены вне Git и связаны с конфигом/коммитом.
7. Для submission пройдена автономная проверка ZIP и измерен целевой runtime.

Результаты разных split или масок нельзя объединять в один рейтинг. Значения на
32 старых dev-последовательностях служат исследовательской диагностикой и не
заменяют verification полного validation.
