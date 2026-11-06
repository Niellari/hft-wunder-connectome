# Рабочая область Никиты

Краткая навигация по исследованиям:

- [ключевые метрики](Metrics.md);
- [эксперименты и сравнения](reports/01_METRICS_AND_EXPERIMENTS_RU.md);
- [архитектурные решения и идеи](reports/02_ARCHITECTURE_IDEAS_RU.md);
- [воспроизводимость и артефакты](reports/03_REPRODUCIBILITY_RU.md).

Задача — исследование baseline и эксперименты с обучаемыми моделями Connectome.
`notebooks/analysis_baseline.ipynb` анализирует исходную ONNX-модель;
`notebooks/configs/model.yaml` задаёт новый процесс обучения и оценки GRU.
`notebooks/model_gru.ipynb` выполняет обучение GRU, сохраняет и загружает веса,
рассчитывает официальную метрику и строит графики таргетов и предсказаний.

Ноутбук загружает `notebooks/configs/model.yaml` и выбирает группы через overrides:
`models/gru@model=v2`, `data=debug`, `training=gru_cpu`. Настройки данных находятся
в `configs/data/debug.yaml`, настройки обучения — в `configs/training/gru_cpu.yaml`.
Первый запуск: две эпохи на CPU, по одному батчу train/validation.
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
`data/debug.yaml` наследует этот конфиг и ограничивает выборку одним батчем.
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
одним батчем проверяет запуск, но не качество на полном validation.
Пример импортов и работы в ноутбуке: [работа с моделями](../../docs/model_workflows.md).
Дальше: полный эксперимент с GRU, затем новые адаптеры и ансамбли.

Материалы Superpowers находятся в рабочей области участника:

- [Согласованная архитектура](superpowers/specs/2026-10-10-model-workflows-design.md).
- [План реализации](superpowers/plans/2026-10-10-model-workflows.md).

Временные служебные материалы хранятся в `.superpowers/sdd/` и исключены из Git.

## Системный атлас 32 dev-батчей

`scripts/system_atlas_study.py` воспроизводит причинное исследование состояний,
weighted A-192, B-252, CatBoost/XGBoost и замороженного `baseline.onnx` на
построчно выровненных прогнозах. Основной результат — discovery-fit линейный
stacker ONNX + weighted A-192: Global WP 0.507076 на внутренней verification
половине против 0.451953 у отдельного boosting. Protected holdout не читался;
32 dev-батча ранее использовались для развития моделей, поэтому требуется
новая внешняя проверка.

Читаемый отчёт и компактный ZIP создаются в
`data/outputs/system_atlas_study/` и
`data/outputs/system_atlas_study_compact.zip`; большие воспроизводимые массивы
остаются локально в `data/outputs/system_atlas_study_full/`.

## Совместный ONNX + XGBoost на полном validation

`scripts/joint_inference_study.py` выполняет чекпоинтный replay всех 1 873
validation-батчей, а `scripts/joint_inference_solution.py`
реализует точный row-wise контракт ONNX + routed weighted F2-192. Итоговый
отчёт, таблицы и локальные cache-файлы находятся в
`data/outputs/joint_inference_study/`; проверенный переносимый архив —
`data/outputs/joint_inference_study_compact.zip`.

На защищённой verification-половине калиброванный ONNX получил Global WP
0.672204, полный blend с A-192 — 0.673327. Точный one-CPU benchmark показал,
что даже 10%-маршрутизация увеличивает цикл `predict` в 2.36 раза, поэтому при
27-минутном лимите рекомендуется ONNX без деревьев. Большие cache-файлы в ZIP
не включаются.
