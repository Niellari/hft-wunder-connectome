# Рабочая область Никиты

## Kaggle: сравнение двух loss на DeepLOB v2

`notebooks/deeplob_v2_loss_ab_shared.ipynb` обучает две DeepLOB v2 из
одинаковых начальных весов: `weighted_mse` и `tail_weighted_mse`. Для обеих
используется общий `DeepLOBModel.fit`, один проход, одна GPU, группа 32 батча,
чанк 100, seed 42 и learning rate 0.001 из базового training-конфига.
`scripts/deeplob_v2_loss_ab.py` сохраняет отдельные manifest, checkpoints и
артефакты для каждого loss. На validation переиспользуется проверенный подбор
linear/sigmoid голов; для каждой модели собираются raw, linear и sigmoid ZIP.
Raw DeepLOB ZIP создаёт стандартный `build_submission`, остальные используют
тот же проверенный ONNX и runtime с выходным преобразованием. Для запуска нужны
Kaggle Internet, одна GPU, секрет `GITHUB_TOKEN`, `train.parquet`,
`valid.parquet` и `valid_mask.parquet`. Полный Kaggle-прогон ещё не выполнен.

## Пример: дообучение ONNX baseline

`notebooks/gru_baseline_weighted_heads_shared.ipynb` — версия `wunder-2-2.ipynb`
для Kaggle без собственного цикла обучения. Первая ячейка загружает ветку
`codex/weighted-mse-training`, затем `scripts/gru_baseline_shared.py` переносит
ONNX-веса starterpack GRU, проверяет их эквивалентность, дообучает модель через
общий `GRUModel.fit` с `TrainingConfig(mode="finetune",
loss={"name": "tail_weighted_mse"})` и сохраняет
артефакт и checkpoint через `hft`. Отдельные discovery/verification-батчи
используются для сравнения raw, linear и sigmoid голов; скрипт создаёт три
submission ZIP. Для запуска нужны `baseline.onnx`, `train.parquet`,
`valid.parquet`, `valid_mask.parquet`, Kaggle Internet и секрет `GITHUB_TOKEN`.
На CPU можно начать с `MAX_TRAIN_BATCHES=16`; `None` обучает один полный проход.
`LOSS_NAME='weighted_mse'` воспроизводит прежний loss. Разные loss сохраняются
в отдельные папки `WORK`; для сравнения с предыдущим запуском сохраните
`batch_size=16`, `chunk_length=256` и сопоставьте `raw` на том же validation.
Новый полный Kaggle-прогон ещё не выполнен.

## Пример weighted MSE: лаг таргета

`notebooks/gru_target_lag_shared.ipynb` показывает использование общего
`GRUModel.fit` с `TrainingConfig(loss={"name": "weighted_mse"})`: сравнивает
GRU с 112 признаками и GRU с двумя истинными таргетами прошлого шага через
`hft.evaluation.evaluate`. В Kaggle включите Internet, добавьте секрет
`GITHUB_TOKEN` и прикрепите train/valid Parquet. Первая ячейка клонирует ветку
`codex/weighted-mse-training` с GitHub и установит проект по схеме
`wunder-2.ipynb`. В ноутбуке `MAX_TRAIN_BATCHES=None` означает один полный
проход; на CPU начните с `16` для проверки запуска.

Адаптер `scripts/target_lag.py` обнуляет лаг на первом шаге каждого батча.
Оценка с истинным лагом допустима только офлайн: интерфейс submission не
передаёт предыдущие истинные таргеты. Checkpoint для этого ленивого адаптера
пока не предусмотрен, поэтому длительный Kaggle-прогон не возобновляется.

## DeepLOB

[Схема с параметрами](docs/deeplob_parameters.md): слои, формы тензоров
и значения пресетов v2/v3. Изображения:
[PNG](docs/assets/deeplob_parameters.png), [SVG](docs/assets/deeplob_parameters.svg).

Основной пресет теперь `v2`: без ранних временных слоёв, две поздние Conv,
CNN для a, Inception64, LSTM64, группировка i0/i1. Компактный `v3`: одна
поздняя Conv, MLP для a, Inception32, LSTM64. Все различия задаются YAML;
`v1` сохранён для старых запусков и checkpoint.

```sh
# v2 по умолчанию; по одному полному train/validation-батчу
uv run python -m hft.scripts.train.train --config-path=../../../../participants/nikita/notebooks/configs --config-name=model_deeplob data=debug training.epochs=1 training.validation_sample_batches=1 experiment.name=deeplob-v2-check
# v3
uv run python -m hft.scripts.train.train --config-path=../../../../participants/nikita/notebooks/configs --config-name=model_deeplob models/deeplob@model=v3 data=debug training.epochs=1 training.validation_sample_batches=1 experiment.name=deeplob-v3-check
```

Для своего варианта добавьте, например, `model.late_temporal_layers=1`,
`model.auxiliary_encoder=mlp`, `model.inception_channels=32`.
Для notebook: `DEEPLOB_OVERRIDES='["models/deeplob@model=v3","experiment.name=deeplob-v3"]'`.
Каждый запуск получает уникальное имя и сохраняет фактическую архитектуру.
Число состояний v2/v3 — 9/6, число Conv — 15/9. Новые ZIP содержат deployment4
и используют постоянные буферы; старые deployment2/3 читаются. Таблица
допустимых параметров и объяснение поздних слоёв — в
[общем workflow](../../docs/model_workflows.md#настройка-архитектуры).

Повторный замер собранных ZIP дал v2≈1.66×, v3≈1.43× времени GRU на одном
CPU. Оба notebook прошли ограниченный запуск с обучением, validation и ZIP;
[протокол и результаты](superpowers/reports/2026-10-25-deeplob-presets.md).
После изменения архитектуры требуется обучение; качество компактных
вариантов и часовой лимит сервера этими числами не подтверждаются.

### Исходный v1

Ниже сохранено описание первоначального v1 и его исторического прогона.
Для повторения выберите `models/deeplob@model=v1 experiment.name=deeplob-v1`.

[Новый notebook](notebooks/model_deeplob.ipynb) содержит обучение, validation,
save/load, графики и сборку ZIP. [Схема](docs/assets/deeplob.svg) показывает
перестановку, проекции и все временные свёртки.

Канонические 112 признаков разделяются на ветки 52/52/8. Два stride-слоя
уменьшают ширину до 13/13/2; свёртки на всю ширину дают 32+32+16 карт.
После каждого пространственного слоя — две причинные временные `(4×1)`.
Далее Inception на 192 карты, LSTM на 64 компоненты и два выхода.
Проекции начинаются с единичной матрицы; `model.use_projection=false`
отключает их для нового эксперимента. Порядок p/v зафиксирован по
согласованной гипотезе; физический смысл уровней и эффект признаков сделок
требуют отдельных экспериментов.

Из корня репозитория:

```sh
uv run jupyter lab participants/nikita/notebooks/model_deeplob.ipynb
uv run python -m hft.scripts.train.train --config-path=../../../../participants/nikita/notebooks/configs --config-name=model_deeplob models/deeplob@model=v1 data=debug training.epochs=1 training.validation_sample_batches=1 experiment.name=deeplob-smoke-01
uv run python -m hft.scripts.validate.validate --config-path=../../../../participants/nikita/notebooks/configs --config-name=model_deeplob models/deeplob@model=v1 data=debug experiment.name=deeplob-smoke-01
uv run python -m hft.scripts.build_submission.build_submission --config-path=../../../../participants/nikita/notebooks/configs --config-name=model_deeplob models/deeplob@model=v1 experiment.name=deeplob-smoke-01
```

Имя `deeplob-smoke-01` задаёт пути артефакта, checkpoint, отчёта и ZIP;
для повторного запуска выберите новое имя. В notebook имя создаётся из
даты, времени и случайного суффикса. Конфиг `model_deeplob.yaml` по умолчанию
задаёт пять эпох и полные данные; notebook ограничивает первый прогон
одной эпохой и одним батчем каждого split. Для полного эксперимента передайте
в `DEEPLOB_OVERRIDES` JSON-список
`["data=connectome","training.epochs=5","training.validation_sample_batches=50"]`.
В отдельном worktree данные читаются из общего каталога через `HFT_DATA_ROOT`
для notebook либо `data.train=... data.valid=...` для CLI.

Для продолжения: `load_model(checkpoint_path)`, затем `fit` с прежними
источниками, совместимым TrainingConfig и **новым** checkpoint_dir.
Обученные проекции сохраняются, AdamW создаётся заново. epochs задаёт
общее число эпох. [Пример продолжения](../../docs/model_workflows.md) общий с GRU.

Исторический ZIP v1 использовал deployment версии 3 с 23 явными состояниями.
Новые сборки используют deployment4; старые ZIP DeepLOB3 и GRU2 поддерживаются.

Сохранённый прогон `deeplob-v1-20261021-211145-a66bbc8d`: одна эпоха, train ID 43601, validation ID 171115003. WP=0.024442 на 510 оцениваемых строках; обучение со встроенной validation 13.31 с. ZIP 623,710 байт, реальная погрешность ONNX 3.35e-08; 2434 CPU-шагов/с на 512 шагах. Результат относится к ограниченному прогону. Веса и отчёт находятся в локальной `data/`, ZIP — в `submissions/`.

Задача — исследование baseline и эксперименты с обучаемыми моделями Connectome.
`notebooks/analysis_baseline.ipynb` анализирует исходную ONNX-модель;
`notebooks/configs/model.yaml` задаёт новый процесс обучения и оценки GRU.
`notebooks/model_gru.ipynb` выполняет обучение GRU, сохраняет и загружает веса,
рассчитывает официальную метрику и строит графики таргетов и предсказаний.

Ноутбук загружает `notebooks/configs/model.yaml` и выбирает группы через overrides:
`models/gru@model=v2`, `data=debug`, `training=gru_cpu`. Настройки данных находятся
в `configs/data/debug.yaml`, настройки обучения — в `configs/training/gru_cpu.yaml`.
Первый запуск: две эпохи на CPU, по одной последовательности train/validation.
Для полного эксперимента выберите `data=connectome` вместо `data=debug`. Новое имя запуска
создаётся в ячейке конфигурации; существующие артефакты не перезаписываются.
После изменения YAML выполните ячейки сверху вниз в Python из `.venv`.

Открыть ноутбук из корня репозитория:

```sh
uv run jupyter lab participants/nikita/notebooks/model_gru.ipynb
```

Версии находятся в `notebooks/configs/models/gru/`: v1 использует 128 скрытых
компонент, v2 — 64. Общая база и база семейства подключаются через Hydra defaults.
Пути и настройки данных находятся локально в `notebooks/configs/data/connectome.yaml`;
`data/debug.yaml` наследует этот конфиг и ограничивает выборку одной последовательностью.
Исходные Parquet-файлы остаются общими в корневой `data/`. Настройки обучения
находятся локально в `notebooks/configs/training/default.yaml`: эпохи, длина
фрагмента, learning rate, weight decay, gradient clip, устройство и seed.
`training/gru_cpu.yaml` наследует локальный default и задаёт две эпохи на CPU;
число эпох для ноутбука меняйте именно в `gru_cpu.yaml`.
Все относительные пути отсчитываются от корня репозитория.

Установка и запуск из корня репозитория:

```sh
uv sync --locked
uv run python -m hft.scripts.train.train --config-path=../../../../participants/nikita/notebooks/configs --config-name=model data=debug
uv run python -m hft.scripts.validate.validate --config-path=../../../../participants/nikita/notebooks/configs --config-name=model data=debug
uv run python -m hft.scripts.build_submission.build_submission --config-path=../../../../participants/nikita/notebooks/configs --config-name=model
```

Относительный `--config-path` Hydra отсчитывает от модуля точки входа;
показанные команды ведут к конфигам участника. Можно передать абсолютный путь.
Артефакты записываются в `participants/nikita/data/artifacts/`, отчёты и логи
Hydra — в `participants/nikita/data/outputs/`,
ZIP — в `participants/nikita/submissions/`. Крупные файлы не добавляются в Git.
Исходные данные общие: `data/train.parquet`, `data/valid.parquet`.
Исходные ONNX-веса для анализа находятся в `participants/nikita/data/baseline.onnx`.

Повторный запуск требует новых имён выходных артефактов/отчётов. Ограничение
одной последовательностью проверяет запуск, но не качество на полном validation.
Пример импортов и работы в ноутбуке: [работа с моделями](../../docs/model_workflows.md).
Дальше: полный эксперимент с GRU, затем новые адаптеры и ансамбли.

Материалы Superpowers находятся в рабочей области участника:

- [Согласованная архитектура](superpowers/specs/2026-10-10-model-workflows-design.md).
- [План реализации](superpowers/plans/2026-10-10-model-workflows.md).

Временные служебные материалы хранятся в `.superpowers/sdd/` и исключены из Git.

## Мониторинг и продолжение GRU

В `training/default.yaml` включены проверки до обучения и каждые 1000 батчей
на фиксированных 50 validation ID с seed 42. После validation сохраняются
веса и позиция в `data/checkpoints/<experiment.name>/batch-.../`; в конце
эпохи выполняется обычная validation. Отдельного интервала сохранения нет.

Продолжение: `load_model(checkpoint_path)`, затем `fit(...)` с теми же
источниками, параметрами и новым checkpoint_dir. AdamW создаётся заново;
epochs означает общее число эпох. Старые checkpoints не перезаписываются.
Подробный [пример конфигурации и load → fit](../../docs/model_workflows.md).
Текущий notebook и его результаты не изменяются; пример предназначен
для нового запуска. В новых конфигах validation определяется data.valid,
а флаг validation_during_fit больше не нужен.

Обучение, validation и сохранения общие для подклассов `PyTorchModel`;
в GRU остаются сеть и обработка батча. Статистика выводится через Loguru.
Каждый новый checkpoint содержит `weights.pt` и `metadata.yaml`: текущие
и лучшие веса, конфигурацию, позицию и отчёты.

`training.batch_size=16` или `32` включает обучение группами батчей; значение
по умолчанию — 1. Состояние каждого батча переносится между его чанками.
Группы сокращаются на границе validation, проверки сохраняют интервал 1000.
Логирование происходит на ближайшем завершении группы после заданного порога.
При продолжении размер группы сохраняется.

Ширина входа выводится из `data.feature_columns`; `null` использует исходную
схему соревнования. Вычисление новых признаков размещается внутри модели.
Validation seed в YAML наследует `training.seed`; для отдельного фиксированного
набора можно явно задать `validation_sample_seed=42`.

`experiment.name` — имя запуска для путей результатов. Например,
`experiment.name=gru-v2-seed42-run2` записывает checkpoints в
`data/checkpoints/gru-v2-seed42-run2/`. При новом запуске задайте новое имя.
Для короткой проверки без mini-validation используйте
`training.validation_every_batches=0`; обновления весов по чанкам продолжаются.
