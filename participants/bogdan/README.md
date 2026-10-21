# HFT MICRO — карта исследований Alfa Connectome

Это входная точка в завершённые исследования Bogdan. Здесь нет весов, больших
prediction-файлов и кэшей: они намеренно остаются локальными. Здесь есть
проверяемая история экспериментов, их смысл и ссылки на полные отчёты.

Начать стоит с [полной таблицы результатов](RESULTS.md): в ней один ряд на
каждый сохранённый запуск, исходные **29/29 гипотез**, восемь гипотез Wave 6,
контроли, Stage C и исторические superseded-запуски. Машиночитаемый источник тех
же фактов — [`registry/runs.jsonl`](registry/runs.jsonl); `RESULTS.md` всегда
генерируется из него, а не ведётся вручную.

## Что уже можно считать результатом

Задача — каузально предсказывать два таргета. Основная локальная метрика —
Global Weighted Pearson (Global WP). Главный сравнимый режим — F2-B: CatBoost,
512 train-последовательностей × 1,024 post-warm-up строк, неизменяемые 32 dev
последовательности, seed 42 и preprocessing, обученный только на train.
Референс F2-B — **0.364162**.

На этом же dev лучшая наблюдаемая точка — Stage C `S02+E04+P1`, **0.371388**,
но её парный интервал против S02+E04 пересекает ноль. Это не выбранная модель,
а локальное наблюдение. Официальной валидации и protected holdout результата
здесь нет; сравнивать Global WP между разными `protocol_id` нельзя.

## Как читать обозначения

Коды — не названия моделей и не скрытая HFT-терминология. Это компактные метки
проверяемых представлений признаков:

| Префикс | Простыми словами | Примеры |
|---|---|---|
| `F` | исходные/базовые наборы causal features и их абляции | `F0`, `F2`, `F2-VT` |
| `S` | структура одного snapshot: распределение значений, концентрация, связи групп | `S01` order statistics, `S02` concentration, `S05` graph |
| `E` | события и изменения во времени: всплески, recovery, activity | `E01` change-flow, `E04` activity/shape, `E06` excitation |
| `T` | временные представления прошлого: history, event-time, CUSUM, wavelets, kernels | `T01`–`T09` |
| `X` | составные causal признаки: lead-lag, interactions, prototypes, adaptive normalization | `X01`–`X04` |
| `L` | сжатые и learned representations | `L01` next-feature encoder, `L02` contrastive encoder, `L03` projection/PCA |
| `G/K/C/P` | Wave 6: динамика формы распределения, локальная геометрия, коллективная организация и направленность | `G1`, `K1`, `C1`, `P1` |

Суффикс `_CONTROL`, `_PCA`, `_RANDOM`, `_STATIC`, `_SCRAMBLED` означает
сопоставимый контроль. Он нужен, чтобы отличить пользу идеи от эффекта ширины
признаков, PCA, случайной проекции или простой активности. Контроль с более
высоким WP — содержательный отрицательный результат, а не «плохой запуск».

## Все направления и где читать результаты

| Направление | Что конкретно проверялось | Все ID / варианты | Главный итог | Полный отчёт |
|---|---|---|---|---|
| Feature Matrix v2 | Какие базовые causal families вообще полезны; CatBoost и compact MLP | `F0`–`F4`, CatBoost/MLP | F2 выбран как полезная family на раннем dev | [Feature Matrix](experiments/01-feature-engineering/feature-matrix-v2/README.md) |
| F2 decomposition | Какая часть F2 даёт наблюдаемое улучшение | `P`, `PD`, `VT` | Самый большой измеренный вклад — VT | [Decomposition](experiments/01-feature-engineering/f2-decomposition-v1/README.md) |
| Capacity × Data | Как число последовательностей и строк на последовательность влияет на F2 CatBoost | `A`–`E` | B (512×1,024) — рабочий reference; D-B неубедителен | [F2 scaling](experiments/01-feature-engineering/f2-scaling-v1/README.md) |
| Wave 1 | Snapshot structure и change features без допущений о физическом стакане | `S01`, `S02`, `S04`, `S07`, `E01`, `E02`, `E05` | S02/S01 дали положительные точки, но CI пересекают ноль | [Wave 1](experiments/01-feature-engineering/wave1-v1/README.md) |
| Wave 2 | Train-only matching, graph, shock/recovery, activity mismatch, excitation | `S03`, `S03_CONTROL`, `S05`, `S05_CONTROL`, `E03`, `E04`, `E04_CONTROL`, `E06` | Простые контроли не хуже сложных объяснений; E04 activity — важный контроль | [Wave 2](experiments/01-feature-engineering/wave2-v1/README.md) |
| Wave 3 | Длинная история, event-time, change points, Haar и recurrence | `T01_128`, `T01_512`, `T01_2048`, `T01_NEAR`, `T02_EVENT`, `T02_ROW`, `T03_CUSUM`, `T03_LOCAL`, `T05_HAAR`, `T05_STATS`, `T09_RECURRENCE`, `T09_SHUFFLED_STATE` | Дальняя история не установлена; controls не подтверждают заявленные механизмы | [Wave 3](experiments/02-temporal-representations/wave3-v1/README.md) |
| Wave 4 | Nonlinear windows, path signatures, kernels и motifs | `T06`, `T04_SIGNATURE`, `T04_LEADLAG`, `T04_CONTROL`, `T07_KERNELS`, `T07_CONTROL`, `T08_MOTIFS`, `T08_SHUFFLED` | Нет подтверждённого улучшения F2-B; lead-lag и motifs отрицательны | [Wave 4](experiments/02-temporal-representations/wave4-v1/README.md) |
| Wave 5 | Lead-lag, compact interactions, prototypes, adaptive normalization и learned encoders | `X01`, `X02`, `X03`, `X04`; `S06`, `L01`, `L02`, `L03` и PCA/random/static/scrambled controls | 16/16 конфигураций независимо rescored; ни одна идея не подтверждена после учёта controls/selection | [Wave 5 closure](experiments/03-learned-representations/wave5-v1/README.md) |
| Wave 6 | Восемь заранее заданных свойств landscape dynamics | `G1/G2`, `K1/K2`, `C1/C2`, `P1/P2` и matched controls | G1 nominally positive, P1 promising point; оба только exploratory | [Wave 6](experiments/04-modeling/wave6-v1/README.md) |
| Wave 6 Stage C | Предварительно зафиксированные сочетания G1/P1 со старыми S02/E04 activity features | `G1+P1`, `S02+E04`, `+G1`, `+P1`, `+G1+P1` | Нет подтверждённой дополнительной ценности G1/P1; reserve не читался | [Stage C](experiments/04-modeling/wave6-v1/README.md) |

## Что означает «проверено» и что — нет

- **independently rescored / verified**: сохранённые aligned dev predictions
  были отдельно пересчитаны через GlobalAccumulator; это технически валидный
  локальный результат.
- **exploratory**: один и тот же dev использовался для выбора направлений,
  поэтому положительная точка или даже nominal CI не равны подтверждению.
- **historical; excluded**: прежний provisional/superseded запуск сохранён для
  provenance, но не участвует в каноническом сравнении.

## Полезные переходы

- [Полная генерируемая история с метриками и controls](RESULTS.md)
- [Схема и правила реестра](registry/README.md)
- [Baseline и EDA на другом протоколе](experiments/00-baselines/README.md)
- [Validation contract](docs/VALIDATION_CONTRACT.md) и [research workflow](docs/RESEARCH_WORKFLOW.md)

Для воспроизведения только отчёта: `uv run python
participants/bogdan/src/evaluation/registry.py`. Для нового эксперимента нельзя
переносить лучший dev score как готовую модель: сначала нужен согласованный
split и отдельная validation-проверка.
