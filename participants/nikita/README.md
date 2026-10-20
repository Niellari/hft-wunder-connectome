# Рабочая область Никиты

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
