# Исследования anabol

Рабочая область участника anabol: предобработка данных, инженерия признаков,
анализ статистических зависимостей и разработка информативного вектора состояния
для Connectome. Экономическая интерпретация анонимных компонентов требует
отдельного обоснования.

## Текущий статус

H2 — структура переходов строк: **COMPLETE** на новом TRAIN из `data1` через `ANABOL_TRAIN_PATH`: 10 607 батчей, 212 129 393 пары, nonfinite transitions = 0. Подтверждены асинхронные и неоднородные обновления признаков; clock-time/event cadence остаётся unresolved. Ноутбук содержит таблицы и пять графиков из сохранённых агрегатов.

Архитектура исследовательских ролей зафиксирована. H0 — описательный анализ
профилей TRAIN-батчей, соседства row groups и кандидатных групп — выполнен
на 128 основных батчах. Итоговый вердикт и ограничения приведены в отчёте;
модели и предсказательная ценность не проверялись.

## Материалы

- [Ключевые результаты исследований](research/2026-10-31-key-results.md): краткий обзор H0–H6 для команды.
- [H5: зеркальное сходство ценовых сторон](research/2026-10-31-H5-side-price-symmetry.md) и [ноутбук](notebooks/experiments/H5_side_price_symmetry.ipynb).
- [H6: физический смысл нормированных `p` — дизайн исследования](research/2026-11-01-H6-normalized-price-physical-meaning.md), [результаты](research/2026-11-01-H6-normalized-price-physical-meaning-results.md) и [ноутбук](notebooks/experiments/H6_normalized_price_decomposition.ipynb). Полный TRAIN census выполнен только по 44 полям `p`; физический смысл препроцессинга остаётся неидентифицированным.

- [H2: априорная таблица и протокол](superpowers/plans/2026-10-26-H2-row-time-structure.md).
- [H2: результаты и ограничения](research/2026-10-26-H2-row-structure.md) и [ноутбук](notebooks/experiments/H2_row_structure.ipynb).

- [Исследовательская выжимка](research/2026-10-12-feature-engineering.md).
- [Отчёт H0 по профилям батчей](research/2026-10-13-H0-batch-profiles.md).
- [Ноутбук H0 с визуализациями](notebooks/experiments/H0_batch_profiles.ipynb).
- [Ноутбук H1 по центрированию фичей](notebooks/experiments/H1_feature_centering.ipynb): сдвиг `(mean − median) / std` внутри каждого батча; путь к TRAIN задаётся `ANABOL_TRAIN_PATH` и в ноутбук не записывается.
- [Ноутбук H3 по лаговым корреляциям](notebooks/experiments/H3_lag_correlations.ipynb): автокорреляция фичей и связь `t0(t)` с `t1(t+tau)` внутри батча. Скан — `python -m participants.anabol.scripts.research.h3_lag_corr` при заданном `ANABOL_TRAIN_PATH`. Конфиг `notebooks/configs/h3_lag_corr.yaml`.
- [Дизайн рабочей области](superpowers/specs/2026-10-12-research-workspace-design.md).
- [Критическое ревью](superpowers/reviews/2026-10-12-design-review.md).
- [Архитектура ролей и рабочий процесс](agents/WORKFLOW.md).
- [Исследователь](agents/researcher.md), [архитектор](agents/architect.md), [аналитик](agents/analyst.md), [ревьюер](agents/reviewer.md).
- [Правила ноутбуков](notebooks/README.md).
- [Локальные термины](Termins.md).
- [План внедрения процесса](superpowers/plans/2026-10-13-agent-research-workflow.md).
- [История изменений](CHANGELOG.md).

В документах подробно описан только текущий первый этап; будущие исследования
остаются на уровне идей до отдельной постановки. Архитектура ролей задаёт
передачу между исследователем, аналитиком, архитектором и ревьюером; пользователь
утверждает запуск и выбирает следующий вопрос. Это не результаты анализа.

## Данные и окружение

Исходные данные общие: `data/train.parquet`, `data/valid.parquet` и
`data/valid_mask.parquet` относительно корня репозитория. TRAIN в корне не
проходит чтение Parquet footer; для H0 использована целая копия, выбранная
через локальный `ANABOL_TRAIN_PATH`. Исходный порядок 112 признаков сохраняется
на внешней границе модели.

Проект рекомендует uv и Hydra/OmegaConf. Они отсутствовали в доступном для H0
окружении, поэтому запуск использовал установленный Python и PyYAML без
изменения общих зависимостей. Артефакты H0 находятся локально в
`data/outputs/` и игнорируются Git.

## Границы работы

Изменения этой задачи ограничены participants/anabol. Корневой AGENTS.md
действует в полном объёме. Общий пакет hft, исходные датасеты и рабочие области
других участников используются для чтения. Предложения изменений ядра
выносятся в отдельное обсуждение и PR.
