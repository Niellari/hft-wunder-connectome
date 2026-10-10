# Рабочая область Никиты

Задача — исследование baseline и эксперименты с обучаемыми моделями Connectome.
`notebooks/analysis_baseline.ipynb` анализирует исходную ONNX-модель;
`notebooks/configs/model.yaml` задаёт новый процесс обучения и оценки GRU.

Версии находятся в `notebooks/configs/models/gru/`: v1 использует 128 скрытых
компонент, v2 — 64. Общая база и база семейства подключаются через Hydra defaults.
Группы данных и обучения берутся из установленного `hft` через searchpath.
Все относительные пути отсчитываются от корня репозитория.

Установка и запуск из корня репозитория:

```sh
uv sync --locked
uv run python -m hft.scripts.train.train --config-path=../../../../participants/nikita/notebooks/configs --config-name=model data.max_sequences=1
uv run python -m hft.scripts.validate.validate --config-path=../../../../participants/nikita/notebooks/configs --config-name=model data.max_sequences=1
uv run python -m hft.scripts.build_submission.build_submission --config-path=../../../../participants/nikita/notebooks/configs --config-name=model
```

Относительный `--config-path` Hydra отсчитывает от модуля точки входа;
показанные команды ведут к конфигам участника. Можно передать абсолютный путь.
Артефакты записываются в `artifacts/nikita/`, отчёты — в `outputs/nikita/`,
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
