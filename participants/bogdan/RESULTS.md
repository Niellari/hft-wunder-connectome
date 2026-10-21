# Alfa Connectome — история исследований HFT MICRO
## Краткое резюме
Задача — причинный прогноз двух таргетов, оцениваемый Global Weighted Pearson. Главный сопоставимый локальный протокол `f2-b-512x1024-dev32-seed42`: seed 42, 512 train-role последовательностей × 1 024 post-warm-up строк, неизменяемый dev из 32 последовательностей, preprocessing только на train и sequence-local причинные преобразования. Его reference F2-B равен 0.364162. Официальная валидация и protected holdout здесь не публикуются.

Лучшая наблюдаемая точка в общем протоколе F2-B — зафиксированный Stage C `S02+E04+P1` (0.371388), далее E04 только с activity (0.370756) и S02 (0.370373). Его парный интервал относительно S02+E04 пересекает ноль, поэтому модель не продвигается. Все приведённые оценки — сохранённые dev predictions, независимо пересчитанные там, где это указано в closure. Это exploratory-измерения на одном фиксированном dev, не рейтинг между protocol_id и не доказательство обобщения.

## Протоколы и сила свидетельств

| Protocol | Назначение / reference | Область сравнения и ограничение |
|---|---|---|
| `feature-matrix-dev32-seed42` | Feature Matrix, декомпозиция и scaling данных | Ранний dev32; сравнение допустимо только внутри этого блока. |
| `f2-b-512x1024-dev32-seed42` | Reference F2-B и Waves 1–6 | Один повторно использованный dev из 32 последовательностей; нет official/holdout-подтверждения. |

В таблицах **Δ baseline** — сохранённая разность с baseline строки. **Контроль / Δ к нему** — только matched-сравнение дизайна, а не новый baseline.

## Покрытие исходных 29 гипотез

Этот индекс строится из того же реестра, что и подробные таблицы ниже. У одной гипотезы может быть несколько реализаций и matched-контроль; отрицательные результаты не исключаются.

| Исходная гипотеза | Завершённые сохранённые варианты | Где оценивалась |
|---|---|---|
| `S01` | `S01` | [подробные строки](experiments/01-feature-engineering/wave1-v1/README.md) |
| `S02` | `S02` | [подробные строки](experiments/01-feature-engineering/wave1-v1/README.md) |
| `S03` | `S03`, `S03_CONTROL` | [подробные строки](experiments/01-feature-engineering/wave2-v1/README.md) |
| `S04` | `S04` | [подробные строки](experiments/01-feature-engineering/wave1-v1/README.md) |
| `S05` | `S05`, `S05_CONTROL` | [подробные строки](experiments/01-feature-engineering/wave2-v1/README.md) |
| `S06` | `S06`, `S06_PCA` | [подробные строки](experiments/03-learned-representations/wave5-v1/README.md) |
| `S07` | `S07` | [подробные строки](experiments/01-feature-engineering/wave1-v1/README.md) |
| `E01` | `E01` | [подробные строки](experiments/01-feature-engineering/wave1-v1/README.md) |
| `E02` | `E02` | [подробные строки](experiments/01-feature-engineering/wave1-v1/README.md) |
| `E03` | `E03` | [подробные строки](experiments/01-feature-engineering/wave2-v1/README.md) |
| `E04` | `E04`, `E04_CONTROL` | [подробные строки](experiments/01-feature-engineering/wave2-v1/README.md) |
| `E05` | `E05` | [подробные строки](experiments/01-feature-engineering/wave1-v1/README.md) |
| `E06` | `E06` | [подробные строки](experiments/01-feature-engineering/wave2-v1/README.md) |
| `T01` | `T01_128`, `T01_2048`, `T01_512`, `T01_NEAR` | [подробные строки](experiments/02-temporal-representations/wave3-v1/README.md) |
| `T02` | `T02_EVENT`, `T02_ROW` | [подробные строки](experiments/02-temporal-representations/wave3-v1/README.md) |
| `T03` | `T03_CUSUM`, `T03_LOCAL` | [подробные строки](experiments/02-temporal-representations/wave3-v1/README.md) |
| `T04` | `T04_CONTROL`, `T04_LEADLAG`, `T04_SIGNATURE` | [подробные строки](experiments/02-temporal-representations/wave4-v1/README.md) |
| `T05` | `T05_HAAR`, `T05_STATS` | [подробные строки](experiments/02-temporal-representations/wave3-v1/README.md) |
| `T06` | `T06`, `T06`, `T06` | [подробные строки](experiments/02-temporal-representations/wave4-v1/README.md) |
| `T07` | `T07_CONTROL`, `T07_KERNELS` | [подробные строки](experiments/02-temporal-representations/wave4-v1/README.md) |
| `T08` | `T08_MOTIFS`, `T08_SHUFFLED` | [подробные строки](experiments/02-temporal-representations/wave4-v1/README.md) |
| `T09` | `T09_RECURRENCE`, `T09_SHUFFLED_STATE` | [подробные строки](experiments/02-temporal-representations/wave3-v1/README.md) |
| `X01` | `X01`, `X01_SCRAMBLED` | [подробные строки](experiments/03-learned-representations/wave5-v1/README.md) |
| `X02` | `X02`, `X02_COMPONENTS` | [подробные строки](experiments/03-learned-representations/wave5-v1/README.md) |
| `X03` | `X03`, `X03_PCA` | [подробные строки](experiments/03-learned-representations/wave5-v1/README.md) |
| `X04` | `X04`, `X04_STATIC` | [подробные строки](experiments/03-learned-representations/wave5-v1/README.md) |
| `L01` | `L01`, `L01_PCA` | [подробные строки](experiments/03-learned-representations/wave5-v1/README.md) |
| `L02` | `L02`, `L02_RANDOM` | [подробные строки](experiments/03-learned-representations/wave5-v1/README.md) |
| `L03` | `L03`, `L03_PCA` | [подробные строки](experiments/03-learned-representations/wave5-v1/README.md) |

## Декомпозиция F2

Наибольший измеренный вклад в улучшение F2 дал VT. **Scope:** Только локальный dev; один цикл декомпозиции. [Подробный отчёт](experiments/01-feature-engineering/f2-decomposition-v1/README.md).

| ID | Что проверялось | Global WP | Δ baseline | Контроль / Δ к нему | Вывод | Статус свидетельств | Источник |
|---|---|---:|---:|---|---|---|---|
| `P` | Декомпозиция F2: компонент P | 0.294810 | — | — | Парный CI не восстановлен; это только описательное сравнение на фиксированном dev. | проверен | [f2-decomposition-v1](experiments/01-feature-engineering/f2-decomposition-v1/README.md) |
| `PD` | Декомпозиция F2: компонент P+PD | 0.269786 | — | — | Парный CI не восстановлен; это только описательное сравнение на фиксированном dev. | проверен | [f2-decomposition-v1](experiments/01-feature-engineering/f2-decomposition-v1/README.md) |
| `VT` | Декомпозиция F2: компонент VT | 0.303173 | — | — | Парный CI не восстановлен; это только описательное сравнение на фиксированном dev. | проверен | [f2-decomposition-v1](experiments/01-feature-engineering/f2-decomposition-v1/README.md) |

## Масштабирование F2

Более разнообразные train-последовательности улучшили B относительно A; выигрыш D-B неубедителен. **Scope:** Вложенные бюджеты данных и один dev-раздел. [Подробный отчёт](experiments/01-feature-engineering/f2-scaling-v1/README.md).

| ID | Что проверялось | Global WP | Δ baseline | Контроль / Δ к нему | Вывод | Статус свидетельств | Источник |
|---|---|---:|---:|---|---|---|---|
| `B` | Масштабирование F2: 512 последовательностей × 1 024 строки | 0.364162 | — | — | Парный CI не восстановлен; это только описательное сравнение на фиксированном dev. | проверен | [f2-scaling-v1](experiments/01-feature-engineering/f2-scaling-v1/README.md) |
| `C` | Масштабирование F2: 2 048 × 256 | 0.350313 | — | — | Парный CI не восстановлен; это только описательное сравнение на фиксированном dev. | проверен | [f2-scaling-v1](experiments/01-feature-engineering/f2-scaling-v1/README.md) |
| `D` | Масштабирование F2: 512 × 4 096 | 0.368923 | — | — | Парный CI не восстановлен; это только описательное сравнение на фиксированном dev. | проверен | [f2-scaling-v1](experiments/01-feature-engineering/f2-scaling-v1/README.md) |
| `E` | Масштабирование F2: 2 048 × 1 024 | 0.354625 | — | — | Парный CI не восстановлен; это только описательное сравнение на фиксированном dev. | проверен | [f2-scaling-v1](experiments/01-feature-engineering/f2-scaling-v1/README.md) |

## Матрица признаков v2

В этой матрице F2 оказалась полезной причинной семьёй признаков. **Scope:** Малый фиксированный dev; строки CatBoost и MLP зависят от архитектуры. [Подробный отчёт](experiments/01-feature-engineering/feature-matrix-v2/README.md).

| ID | Что проверялось | Global WP | Δ baseline | Контроль / Δ к нему | Вывод | Статус свидетельств | Источник |
|---|---|---:|---:|---|---|---|---|
| `F0` | Базовый набор документированных каналов | 0.268277 | — | — | Парный CI не восстановлен; это только описательное сравнение на фиксированном dev. | проверен | [feature-matrix-v2](experiments/01-feature-engineering/feature-matrix-v2/README.md) |
| `F1` | Первая семья причинных признаков | 0.261509 | — | — | Парный CI не восстановлен; это только описательное сравнение на фиксированном dev. | проверен | [feature-matrix-v2](experiments/01-feature-engineering/feature-matrix-v2/README.md) |
| `F2` | Выбранная семья причинных признаков F2 | 0.312812 | — | — | Парный CI не восстановлен; это только описательное сравнение на фиксированном dev. | проверен | [feature-matrix-v2](experiments/01-feature-engineering/feature-matrix-v2/README.md) |
| `F3` | Альтернативная семья причинных признаков | 0.267270 | — | — | Парный CI не восстановлен; это только описательное сравнение на фиксированном dev. | проверен | [feature-matrix-v2](experiments/01-feature-engineering/feature-matrix-v2/README.md) |
| `F4` | Альтернативная семья причинных признаков | 0.271234 | — | — | Парный CI не восстановлен; это только описательное сравнение на фиксированном dev. | проверен | [feature-matrix-v2](experiments/01-feature-engineering/feature-matrix-v2/README.md) |
| `F0` | Базовый набор документированных каналов | 0.263251 | — | — | Парный CI не восстановлен; это только описательное сравнение на фиксированном dev. | проверен | [feature-matrix-v2](experiments/01-feature-engineering/feature-matrix-v2/README.md) |
| `RESUME1` | hft-micro-feature-matrix-v2-mlp-f1-resume1 | 0.261360 | — | — | Парный CI не восстановлен; это только описательное сравнение на фиксированном dev. | проверен | [feature-matrix-v2](experiments/01-feature-engineering/feature-matrix-v2/README.md) |
| `F2` | Выбранная семья причинных признаков F2 | 0.280029 | — | — | Парный CI не восстановлен; это только описательное сравнение на фиксированном dev. | проверен | [feature-matrix-v2](experiments/01-feature-engineering/feature-matrix-v2/README.md) |
| `F3` | Альтернативная семья причинных признаков | 0.268228 | — | — | Парный CI не восстановлен; это только описательное сравнение на фиксированном dev. | проверен | [feature-matrix-v2](experiments/01-feature-engineering/feature-matrix-v2/README.md) |
| `F4` | Альтернативная семья причинных признаков | 0.251681 | — | — | Парный CI не восстановлен; это только описательное сравнение на фиксированном dev. | проверен | [feature-matrix-v2](experiments/01-feature-engineering/feature-matrix-v2/README.md) |

## Wave 1: признаки событий

Точечные улучшения неубедительны по bootstrap. **Scope:** Exploratory-сравнения на фиксированном dev. [Подробный отчёт](experiments/01-feature-engineering/wave1-v1/README.md).

| ID | Что проверялось | Global WP | Δ baseline | Контроль / Δ к нему | Вывод | Статус свидетельств | Источник |
|---|---|---:|---:|---|---|---|---|
| `E01` | Причинные агрегаты положительного и отрицательного change-flow | 0.367976 | +0.003814 | — | Парный CI не восстановлен; это только описательное сравнение на фиксированном dev. | проверен | [wave1-v1](experiments/01-feature-engineering/wave1-v1/README.md) |
| `E02` | Возраст изменений, длина серий и burstiness обновлений | 0.357843 | -0.006319 | — | Парный CI не восстановлен; это только описательное сравнение на фиксированном dev. | проверен | [wave1-v1](experiments/01-feature-engineering/wave1-v1/README.md) |
| `E05` | Шок относительно train-масштаба и совпадающие экстремумы | 0.365555 | +0.001393 | — | Парный CI не восстановлен; это только описательное сравнение на фиксированном dev. | проверен | [wave1-v1](experiments/01-feature-engineering/wave1-v1/README.md) |
| `S01` | Профили порядковых статистик по документированным группам | 0.369355 | +0.005194 | — | Парный CI не восстановлен; это только описательное сравнение на фиксированном dev. | проверен | [wave1-v1](experiments/01-feature-engineering/wave1-v1/README.md) |
| `S02` | Концентрация, доля top-k и ранговые разрывы | 0.370373 | +0.006211 | — | Парный CI не восстановлен; это только описательное сравнение на фиксированном dev. | проверен | [wave1-v1](experiments/01-feature-engineering/wave1-v1/README.md) |
| `S04` | Латентные факторы, обученные только на train, и ошибки реконструкции | 0.364312 | +0.000150 | — | Парный CI не восстановлен; это только описательное сравнение на фиксированном dev. | проверен | [wave1-v1](experiments/01-feature-engineering/wave1-v1/README.md) |
| `S07` | Квантильные и хвостовые асимметрии сторон | 0.361324 | -0.002838 | — | Парный CI не восстановлен; это только описательное сравнение на фиксированном dev. | проверен | [wave1-v1](experiments/01-feature-engineering/wave1-v1/README.md) |

## Wave 2: структурные и событийные контроли

Контроли не позволяют приписать улучшение заявленной причинной идее. **Scope:** Фиксированный dev; несколько гипотез. [Подробный отчёт](experiments/01-feature-engineering/wave2-v1/README.md).

| ID | Что проверялось | Global WP | Δ baseline | Контроль / Δ к нему | Вывод | Статус свидетельств | Источник |
|---|---|---:|---:|---|---|---|---|
| `E03` | Причинный proxy истощения и восстановления после шока | 0.367387 | +0.003140 | — | Локальный CI положителен; без учёта множественных проверок и holdout это лишь exploratory-результат. | проверен | [wave2-v1](experiments/01-feature-engineering/wave2-v1/README.md) |
| `E04` | Proxy расхождения активности и формы состояния | 0.366503 | +0.002279 | `E04_CONTROL` (-0.004253) | Точечное сравнение неубедительно: локальный CI пересекает ноль. | проверен | [wave2-v1](experiments/01-feature-engineering/wave2-v1/README.md) |
| `E04_CONTROL` | Контроль только с активностью | 0.370756 | +0.006511 | — | Локальный CI положителен; без учёта множественных проверок и holdout это лишь exploratory-результат. | проверен | [wave2-v1](experiments/01-feature-engineering/wave2-v1/README.md) |
| `E06` | Состояния затухающего возбуждения наблюдаемых обновлений | 0.365888 | +0.001435 | — | Точечное сравнение неубедительно: локальный CI пересекает ноль. | проверен | [wave2-v1](experiments/01-feature-engineering/wave2-v1/README.md) |
| `S03` | Устойчивое сопоставление совместно изменяющихся каналов, обученное на train | 0.364770 | +0.000597 | `S03_CONTROL` (-0.001085) | Точечное сравнение неубедительно: локальный CI пересекает ноль. | проверен | [wave2-v1](experiments/01-feature-engineering/wave2-v1/README.md) |
| `S03_CONTROL` | Контроль со случайным сопоставлением | 0.365855 | +0.001629 | — | Точечное сравнение неубедительно: локальный CI пересекает ноль. | проверен | [wave2-v1](experiments/01-feature-engineering/wave2-v1/README.md) |
| `S05` | Признаки графа частичных корреляций | 0.367137 | +0.002961 | `S05_CONTROL` (-0.000590) | Локальный CI положителен; без учёта множественных проверок и holdout это лишь exploratory-результат. | проверен | [wave2-v1](experiments/01-feature-engineering/wave2-v1/README.md) |
| `S05_CONTROL` | Контроль с перемешанным графом | 0.367727 | +0.003625 | — | Локальный CI положителен; без учёта множественных проверок и holdout это лишь exploratory-результат. | проверен | [wave2-v1](experiments/01-feature-engineering/wave2-v1/README.md) |

## Wave 3: временные представления

Предложения по дальней истории не подтверждены. **Scope:** Нет подтверждённого улучшения F2-B. [Подробный отчёт](experiments/02-temporal-representations/wave3-v1/README.md).

| ID | Что проверялось | Global WP | Δ baseline | Контроль / Δ к нему | Вывод | Статус свидетельств | Источник |
|---|---|---:|---:|---|---|---|---|
| `T01_128` | Причинные сводки истории длиной 128 строк | 0.365120 | +0.000891 | — | Точечное сравнение неубедительно: локальный CI пересекает ноль. | проверен | [wave3-v1](experiments/02-temporal-representations/wave3-v1/README.md) |
| `T01_2048` | Причинные сводки истории длиной 2 048 строк | 0.357461 | -0.006540 | — | Точечное сравнение неубедительно: локальный CI пересекает ноль. | проверен | [wave3-v1](experiments/02-temporal-representations/wave3-v1/README.md) |
| `T01_512` | Причинные сводки истории длиной 512 строк | 0.356990 | -0.007373 | — | Точечное сравнение неубедительно: локальный CI пересекает ноль. | проверен | [wave3-v1](experiments/02-temporal-representations/wave3-v1/README.md) |
| `T01_NEAR` | Контроль ближней истории | 0.357121 | -0.007059 | — | Локальный CI отрицателен относительно baseline; вариант не следует продвигать. | проверен | [wave3-v1](experiments/02-temporal-representations/wave3-v1/README.md) |
| `T02_EVENT` | История, индексированная событиями | 0.352160 | -0.012157 | `T02_ROW` (-0.014472) | Локальный CI отрицателен относительно baseline; вариант не следует продвигать. | проверен | [wave3-v1](experiments/02-temporal-representations/wave3-v1/README.md) |
| `T02_ROW` | Контроль с обычной построчной историей | 0.366632 | +0.002508 | — | Локальный CI положителен; без учёта множественных проверок и holdout это лишь exploratory-результат. | проверен | [wave3-v1](experiments/02-temporal-representations/wave3-v1/README.md) |
| `T03_CUSUM` | Состояние смены режима CUSUM | 0.355220 | -0.009034 | `T03_LOCAL` (-0.010534) | Локальный CI отрицателен относительно baseline; вариант не следует продвигать. | проверен | [wave3-v1](experiments/02-temporal-representations/wave3-v1/README.md) |
| `T03_LOCAL` | Контроль локальной инновации | 0.365754 | +0.001437 | — | Точечное сравнение неубедительно: локальный CI пересекает ноль. | проверен | [wave3-v1](experiments/02-temporal-representations/wave3-v1/README.md) |
| `T05_HAAR` | Причинные контрасты и энергии Haar | 0.366903 | +0.002611 | `T05_STATS` (+0.002753) | Точечное сравнение неубедительно: локальный CI пересекает ноль. | проверен | [wave3-v1](experiments/02-temporal-representations/wave3-v1/README.md) |
| `T05_STATS` | Контроль с rolling-статистиками | 0.364150 | -0.000049 | — | Точечное сравнение неубедительно: локальный CI пересекает ноль. | проверен | [wave3-v1](experiments/02-temporal-representations/wave3-v1/README.md) |
| `T09_RECURRENCE` | Ординальное/recurrence-представление | 0.365520 | +0.001274 | `T09_SHUFFLED_STATE` (-0.003824) | Точечное сравнение неубедительно: локальный CI пересекает ноль. | проверен | [wave3-v1](experiments/02-temporal-representations/wave3-v1/README.md) |
| `T09_SHUFFLED_STATE` | Контроль с перемешанным состоянием | 0.369344 | +0.005001 | — | Точечное сравнение неубедительно: локальный CI пересекает ноль. | проверен | [wave3-v1](experiments/02-temporal-representations/wave3-v1/README.md) |

## Wave 4: временные контроли

Ни одно временное представление не подтверждено выше F2-B. **Scope:** Парные контроли и нескорректированные локальные dev-сравнения. [Подробный отчёт](experiments/02-temporal-representations/wave4-v1/README.md).

| ID | Что проверялось | Global WP | Δ baseline | Контроль / Δ к нему | Вывод | Статус свидетельств | Источник |
|---|---|---:|---:|---|---|---|---|
| `T04_CONTROL` | Контроль первого порядка | 0.356803 | -0.007610 | — | Точечное сравнение неубедительно: локальный CI пересекает ноль. | проверен | [wave4-v1](experiments/02-temporal-representations/wave4-v1/README.md) |
| `T04_LEADLAG` | Упорядоченные cross-term lead-lag | 0.352121 | -0.011847 | — | Локальный CI отрицателен относительно baseline; вариант не следует продвигать. | проверен | [wave4-v1](experiments/02-temporal-representations/wave4-v1/README.md) |
| `T04_SIGNATURE` | Упорядоченные подписи второго порядка | 0.364625 | +0.000379 | `T04_CONTROL` (+0.007821) | Точечное сравнение неубедительно: локальный CI пересекает ноль. | проверен | [wave4-v1](experiments/02-temporal-representations/wave4-v1/README.md) |
| `T06` | Ограниченная библиотека нелинейных причинных оконных статистик | 0.360569 | -0.003802 | — | Точечное сравнение неубедительно: локальный CI пересекает ноль. | проверен | [wave4-v1](experiments/02-temporal-representations/wave4-v1/README.md) |
| `T07_CONTROL` | Проекционный контроль | 0.358942 | -0.005386 | — | Точечное сравнение неубедительно: локальный CI пересекает ноль. | проверен | [wave4-v1](experiments/02-temporal-representations/wave4-v1/README.md) |
| `T07_KERNELS` | Фиксированный причинный dilated kernel pooling | 0.363875 | -0.000403 | `T07_CONTROL` (+0.004933) | Точечное сравнение неубедительно: локальный CI пересекает ноль. | проверен | [wave4-v1](experiments/02-temporal-representations/wave4-v1/README.md) |
| `T08_MOTIFS` | Временные мотивы, извлечённые из train | 0.355296 | -0.008750 | `T08_SHUFFLED` (-0.009468) | Локальный CI отрицателен относительно baseline; вариант не следует продвигать. | проверен | [wave4-v1](experiments/02-temporal-representations/wave4-v1/README.md) |
| `T08_SHUFFLED` | Контроль с перемешанными мотивами | 0.364764 | +0.000548 | — | Точечное сравнение неубедительно: локальный CI пересекает ноль. | проверен | [wave4-v1](experiments/02-temporal-representations/wave4-v1/README.md) |

Исторические invalid/superseded попытки сохранены для provenance, но исключены из канонических сравнений.

| ID | Что проверялось | Global WP | Δ baseline | Контроль / Δ к нему | Вывод | Статус свидетельств | Источник |
|---|---|---:|---:|---|---|---|---|
| `T06` | Ограниченная библиотека нелинейных причинных оконных статистик | 0.359533 | -0.004852 | — | Точечное сравнение неубедительно: локальный CI пересекает ноль. | исторический; исключён | [wave4-v1](experiments/02-temporal-representations/wave4-v1/README.md) |
| `T06` | Ограниченная библиотека нелинейных причинных оконных статистик | 0.353238 | -0.010923 | — | Локальный CI отрицателен относительно baseline; вариант не следует продвигать. | исторический; исключён | [wave4-v1](experiments/02-temporal-representations/wave4-v1/README.md) |

## Wave 5: learned и детерминированные представления

У 16 завершённых конфигураций predictions пересчитаны независимо; ни одно преимущество представления не выдержало заявленной семейной осторожности. **Scope:** Один повторно использованный dev и post-selection; target-wise WP в компактном closure ledger не восстановлен. [Подробный отчёт](experiments/03-learned-representations/wave5-v1/README.md).

| ID | Что проверялось | Global WP | Δ baseline | Контроль / Δ к нему | Вывод | Статус свидетельств | Источник |
|---|---|---:|---:|---|---|---|---|
| `X01` | Multi-lag cross-group change interactions | 0.363526 | -0.000636 | `X01_SCRAMBLED` (+0.000372) | Matched scrambling contrast is inconclusive. | verified; target-wise WP not restored in compact closure | [wave5-v1](experiments/03-learned-representations/wave5-v1/README.md) |
| `X01_SCRAMBLED` | Scrambled lag-order control for X01 | 0.363154 | -0.001008 | — | Control member; no standalone causal claim. | verified; target-wise WP not restored in compact closure | [wave5-v1](experiments/03-learned-representations/wave5-v1/README.md) |
| `X02` | Compact nonlinear activity/surprise interactions | 0.365987 | +0.001825 | `X02_COMPONENTS` (-0.002576) | Component control is better; no interaction-specific evidence. | verified; target-wise WP not restored in compact closure | [wave5-v1](experiments/03-learned-representations/wave5-v1/README.md) |
| `X02_COMPONENTS` | Additive-components control for X02 | 0.368563 | +0.004401 | — | Control has the higher point estimate; still exploratory. | verified; target-wise WP not restored in compact closure | [wave5-v1](experiments/03-learned-representations/wave5-v1/README.md) |
| `X03` | Soft clustered geometry of train-only F2 PCA space | 0.358290 | -0.005872 | `X03_PCA` (-0.010811) | Worse than PCA control; original invalid retry is excluded. | verified corrected retry; target-wise WP not restored in compact closure | [wave5-v1](experiments/03-learned-representations/wave5-v1/README.md) |
| `X03_PCA` | Train-only PCA representation control for X03 | 0.369101 | +0.004939 | — | Highest Wave 5 point estimate, but selection-biased and not family-wise robust. | verified; target-wise WP not restored in compact closure | [wave5-v1](experiments/03-learned-representations/wave5-v1/README.md) |
| `X04` | Dynamic normalized group profiles at 64/256 causal windows | 0.359767 | -0.004395 | `X04_STATIC` (+0.007218) | Directional dynamic-over-static difference is not bootstrap-robust. | verified; target-wise WP not restored in compact closure | [wave5-v1](experiments/03-learned-representations/wave5-v1/README.md) |
| `X04_STATIC` | Static normalization control for X04 | 0.352549 | -0.011613 | — | Control member; no standalone causal claim. | verified; target-wise WP not restored in compact closure | [wave5-v1](experiments/03-learned-representations/wave5-v1/README.md) |
| `L03` | Random projection representation of standardized F2 | 0.364452 | +0.000290 | `L03_PCA` (-0.004537) | PCA control is nominally better; not family-wise robust. | verified; target-wise WP not restored in compact closure | [wave5-v1](experiments/03-learned-representations/wave5-v1/README.md) |
| `L03_PCA` | Train-only PCA control for L03 | 0.368989 | +0.004827 | — | Nominally PCA-favouring; not family-wise robust. | verified; target-wise WP not restored in compact closure | [wave5-v1](experiments/03-learned-representations/wave5-v1/README.md) |
| `S06` | Train-only masked DeepSets encoder representation | 0.365067 | +0.000905 | `S06_PCA` (-0.001706) | Does not beat matched PCA control. | verified; target-wise WP not restored in compact closure | [wave5-v1](experiments/03-learned-representations/wave5-v1/README.md) |
| `S06_PCA` | Train-only PCA control for DeepSets representation | 0.366772 | +0.002610 | — | Control point estimate; no learned advantage demonstrated. | verified; target-wise WP not restored in compact closure | [wave5-v1](experiments/03-learned-representations/wave5-v1/README.md) |
| `L01` | Causal next-feature Conv-64 encoder | 0.365471 | +0.001309 | `L01_PCA` (-0.000765) | Valid retry, but no incremental benefit over temporal PCA. | verified retry; target-wise WP not restored in compact closure | [wave5-v1](experiments/03-learned-representations/wave5-v1/README.md) |
| `L01_PCA` | Temporal PCA control for L01 | 0.366236 | +0.002074 | — | Control point estimate; learned causal objective not supported. | verified; target-wise WP not restored in compact closure | [wave5-v1](experiments/03-learned-representations/wave5-v1/README.md) |
| `L02` | Causal contrastive Conv-128 encoder | 0.361195 | -0.002967 | `L02_RANDOM` (+0.001854) | Weak directional edge over random, but below F2-B and inconclusive. | verified; target-wise WP not restored in compact closure | [wave5-v1](experiments/03-learned-representations/wave5-v1/README.md) |
| `L02_RANDOM` | Frozen-random control for L02 | 0.359342 | -0.004820 | — | Control member; no standalone causal claim. | verified; target-wise WP not restored in compact closure | [wave5-v1](experiments/03-learned-representations/wave5-v1/README.md) |

## Wave 6: динамика landscape

G1 номинально положителен против контроля, P1 — вторичный точечный кандидат; оба результата exploratory. **Scope:** Восемь гипотез на том же dev; reserve не читался. [Подробный отчёт](experiments/04-modeling/wave6-v1/README.md).

| ID | Что проверялось | Global WP | Δ baseline | Контроль / Δ к нему | Вывод | Статус свидетельств | Источник |
|---|---|---:|---:|---|---|---|---|
| `G1` | Causal groupwise quantile-profile shape changes | 0.368575 | +0.004413 | `G1_CONTROL` (+0.006259) | Nominally positive versus matched control; exploratory only. | independently rescored; paired CI recorded | [wave6-v1](experiments/04-modeling/wave6-v1/README.md) |
| `G2` | Causal profile displacement/deformation distance | 0.357918 | -0.006244 | `G2_CONTROL` (-0.005831) | Directionally worse than matched control. | independently rescored; paired CI recorded | [wave6-v1](experiments/04-modeling/wave6-v1/README.md) |
| `K1` | Local regression slope, R² and residual scale | 0.358722 | -0.005440 | `K1_CONTROL` (-0.009731) | Directionally worse than matched control. | independently rescored; paired CI recorded | [wave6-v1](experiments/04-modeling/wave6-v1/README.md) |
| `K2` | Slope acceleration and cross-scale agreement | 0.365781 | +0.001619 | `K2_CONTROL` (+0.000574) | Matched comparison is inconclusive. | independently rescored; paired CI recorded | [wave6-v1](experiments/04-modeling/wave6-v1/README.md) |
| `C1` | Collective directional organization | 0.366637 | +0.002475 | `C1_CONTROL` (+0.001481) | Matched comparison is inconclusive. | independently rescored; paired CI recorded | [wave6-v1](experiments/04-modeling/wave6-v1/README.md) |
| `C2` | Rolling correlation reconfiguration | 0.364379 | +0.000217 | `C2_CONTROL` (-0.002600) | Directionally worse than matched control. | independently rescored; paired CI recorded | [wave6-v1](experiments/04-modeling/wave6-v1/README.md) |
| `P1` | Displacement-to-path directional efficiency | 0.368923 | +0.004762 | `P1_CONTROL` (+0.007015) | Favourable point estimate, but matched CI crosses zero. | independently rescored; paired CI recorded | [wave6-v1](experiments/04-modeling/wave6-v1/README.md) |
| `P2` | Causal trend-phase age and stability change | 0.364894 | +0.000732 | `P2_CONTROL` (-0.000276) | Matched comparison is inconclusive. | independently rescored; paired CI recorded | [wave6-v1](experiments/04-modeling/wave6-v1/README.md) |

## Wave 6 Stage C: зафиксированные комбинации

Предварительно зафиксированные комбинации не установили добавочную ценность G1 или P1 сверх активности S02+E04. **Scope:** Один фиксированный dev; любой доступ к reserve/holdout был запрещён. [Подробный отчёт](experiments/04-modeling/wave6-v1/README.md).

| ID | Что проверялось | Global WP | Δ baseline | Контроль / Δ к нему | Вывод | Статус свидетельств | Источник |
|---|---|---:|---:|---|---|---|---|
| `STAGEC_G1_P1` | Locked G1+P1 combination over F2-B | 0.363966 | -0.000196 | — | No evidence of gain over F2-B. | independently rescored Stage C | [wave6-stagec-v1](experiments/04-modeling/wave6-v1/README.md) |
| `STAGEC_S02_E04` | Locked older S02+E04 activity combination | 0.370092 | +0.005930 | — | Positive point estimate; paired interval crosses zero. | independently rescored Stage C | [wave6-stagec-v1](experiments/04-modeling/wave6-v1/README.md) |
| `STAGEC_S02_E04_G1` | Incremental G1 over locked S02+E04 | 0.367545 | -0.002569 | — | Directionally detrimental; Holm-adjusted result not significant. | independently rescored Stage C | [wave6-stagec-v1](experiments/04-modeling/wave6-v1/README.md) |
| `STAGEC_S02_E04_P1` | Incremental P1 over locked S02+E04 | 0.371388 | +0.001303 | — | Favourable point estimate, but paired interval crosses zero. | independently rescored Stage C | [wave6-stagec-v1](experiments/04-modeling/wave6-v1/README.md) |
| `STAGEC_S02_E04_G1_P1` | Incremental G1+P1 over locked S02+E04 | 0.369750 | -0.000434 | — | No evidence of complementary value. | independently rescored Stage C | [wave6-stagec-v1](experiments/04-modeling/wave6-v1/README.md) |
