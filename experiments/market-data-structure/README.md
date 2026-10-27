# Что реально известно о структуре данных и допустимых причинных преобразованиях?

## Коротко

Это не соревнование моделей, а последовательность EDA, Stage 0 и одного downstream-контроля. Она установила границы безопасной работы: каждая `seq` независима, признаки должны использовать только прошлые строки этой последовательности, а имена анонимизированных колонок не позволяют называть их настоящими уровнями стакана. В лёгком линейном контроле все проверенные структурные добавки ухудшили raw baseline; они не стали общими features.

## Данные и EDA

EDA использовала 256 детерминированно выбранных train-sequences из 8 485, seed `20261014`; в каждой 20 000 строк. Распределения строились по каждой 40-й post-warm-up строке (127 488 строк), а корреляции — по всем допустимым строкам. Selection и protected holdout не читались.

Наблюдения:

- Цели на одной строке сильно anti-associated: Pearson **−0.7358**; их лаговые сдвиги 1–500 почти не меняют это значение. Это co-movement, а не доказательство смысла таргетов.
- Внутри последовательности цели устойчивы: autocorrelation на лаге 1 — 0.9736/0.9755 (`t0`/`t1`), на 100 — 0.4887/0.5143, на 1 000 — 0.0734/0.0918. Это не лицензия использовать будущие labels как признаки.
- Хвосты `|y|≥2` составляют 3.21%/3.59% sampled rows, но дают 9.02%/10.08% веса метрики. Поэтому обычные MSE и unweighted correlation не эквивалентны Global WP.
- Сильнейшие contemporaneous associations — технические `i0_p*`: например `i0_p3→t0` 0.1808 с совпадением знака в 96.1% sequences. Это не conditional importance и не подтверждение order-book семантики.
- Внутри price-like групп наблюдается избыточность (median absolute correlation 0.5178 для i0 и 0.4584 для i1), между группами i0/i1 связь ниже (0.0652). Это только основание проверять компактные представления с контролями.

## Stage 0: что было разрешено исследовать

Stage 0 не обучал CatBoost/MLP/GRU. На 32 train-sequences (640 000 строк) проверялись G01–G03 и был создан registry из 29 исходных hypotheses. Fixed future baseline: CatBoost GPU + F2 scaling-B, 512×1 024 train-строки, seed 42, 32 dev-sequences, Global WP 0.364162. Reserve из 128 train-sequences лишь записан и не читался.

- **G01 — anonymous geometry.** Наблюдаемый порядок price-like групп стабилен, но volume-like колонки часто отрицательны (negative share 0.389–0.641). Нельзя честно строить физические size/OFI/microprice claims. Сопоставление price/volume нестабильно в трёх из четырёх сторон, поэтому парные interactions были ограничены.
- **G02 — update semantics.** Нет ни одной строки, в которой все 112 компонентов не изменились; медиана изменённых компонентов между строками — 38. Это representation events, а не доказанные заявки/сделки.
- **G03 — effective history.** Causal old-window average changes имеют mean absolute partial association 0.014653/0.018131/0.023973/0.026003 для окон 32/128/512/2048 против placebo около 0.0044. Это diagnostic association, не модельная метрика и не выбор горизонта.

Каждая из 29 hypotheses была оставлена `NEEDS_SPECIFICATION`: без точных параметров и matched control идея не считалась готовым экспериментом. Код детерминированного registry/Stage 0 находится в [`run_preprocessing_stage0.py`](run_preprocessing_stage0.py).

## Downstream-контроль структурных представлений

На отдельном fixed protocol (256 train-sequences, 64 selection-sequences, seed `20261015`, one-pass regularized linear model, stride 32) сравнили raw текущие 112 значений с причинными дельтами, residual и frozen graph aggregates. Все selection predictions пересчитаны свежим `GlobalAccumulator`; protected holdout не читался.

| Представление | Width | t0 WP | t1 WP | Global WP | Δ к raw |
| --- | ---: | ---: | ---: | ---: | ---: |
| Raw current | 112 | 0.25665 | 0.23145 | **0.24405** | 0.00000 |
| + standardized deltas / large-update masks | 200 | 0.25484 | 0.21719 | 0.23601 | −0.00804 |
| + common-factor residual deltas | 244 | 0.25369 | 0.21565 | 0.23467 | −0.00938 |
| + frozen residual-graph edge aggregates | 292 | 0.25318 | 0.20714 | 0.23016 | −0.01389 |

Дельты проиграли на 43/64 sequences, residual — на 47/64, graph — на 46/64. Это отрицательный вывод для указанных frozen aggregate features в лёгком linear model, но не опровержение структурной стабильности вообще. Реализация downstream проверки — [`run_structure_downstream.py`](run_structure_downstream.py); общие причины и contracts — [`src/hft/preprocessing`](../../src/hft/preprocessing).

## Полный исходный каталог: 29 hypotheses

Ниже — исходные исследовательские идеи, а не 29 успешных результатов. Stage 0 намеренно требовал конкретного causal contract и matched control до запуска; выполненные варианты и результаты опубликованы в соответствующих статьях каталога `experiments/`.

| ID | Что предлагалось проверить | Фактический статус в истории |
| --- | --- | --- |
| S01 | Квантили, trimmed range и shape текущих анонимных групп. | Выполнен в snapshot/event Wave 1. |
| S02 | Концентрация/HHI, robust ranks и gap-proxy. | Выполнен; положительная точка, нуждается в контролях. |
| S03 | Train-only matching price/volume групп и pair interactions. | Выполнен с random control. |
| S04 | Train-only PCA/SVD factors и residual. | Выполнен в Wave 1. |
| S05 | Partial-correlation graph и spectral features. | Выполнен с shuffled graph control. |
| S06 | Set encoder по 11 токенам стороны против PCA. | Выполнен в Wave 5; не лучше PCA-control. |
| S07 | Асимметрия robust quantile profiles сторон. | Выполнен в Wave 1. |
| E01 | Causal observed change-flow: sign/count/sum дельт. | Выполнен в Wave 1. |
| E02 | Возраст событий, burstiness, Fano/count windows. | Выполнен в Wave 1. |
| E03 | Causal shock/recovery proxy. | Выполнен в Wave 2. |
| E04 | Activity/disagreement proxy между группами. | Выполнен; сильная dev-точка, не независимое подтверждение. |
| E05 | Surprise score и synchronized extremes. | Выполнен в Wave 1. |
| E06 | Causal decayed self/cross-excitation state. | Выполнен в Wave 2. |
| T01 | Дальняя история 128/512/2048 сверх F2. | Выполнен; устойчивого выигрыша нет. |
| T02 | Event-time history против обычных row lags. | Выполнен; event variant хуже контроля. |
| T03 | CUSUM/change-point и local innovation. | Выполнен; CUSUM отрицателен. |
| T04 | Causal path signatures и lead–lag signature. | Выполнен; lead–lag отрицателен. |
| T05 | Causal Haar/energy против rolling stats. | Выполнен; положительная точка неустойчива. |
| T06 | Causal nonlinear pattern library на окнах. | Выполнен; выигрыша не установлено. |
| T07 | Random dilated causal kernels против projections. | Выполнен; paired evidence неубедительно. |
| T08 | Train-derived motifs против shuffled motifs. | Выполнен; motifs хуже контроля. |
| T09 | Recurrence и ordinal patterns. | Выполнен; нет выигрыша над control. |
| X01 | Causal i1↔i0 lead–lag против shuffled history. | Выполнен; неубедительно. |
| X02 | Predeclared conditional regime interactions. | Выполнен; не лучше components-control. |
| X03 | Train-only prototypes/state similarity против PCA. | Выполнен; PCA-control лучше. |
| X04 | Within-sequence adaptive normalization против static. | Выполнен; точка положительна, CI пересекает ноль. |
| L01 | Train-only denoising/next-feature encoder против PCA. | Выполнен; не лучше PCA. |
| L02 | Contrastive causal history encoder против random. | Выполнен; неубедительно. |
| L03 | Compressed temporal dictionary против PCA. | Выполнен; PCA-control лучше. |

## Ограничения и воспроизведение

Здесь смешаны descriptive diagnostics и отдельный контрольный model-run; их нельзя ставить в один рейтинг с F2/CatBoost dev. Измеренные plots, manifests и predictions находятся вне Git в `outputs/hft_micro/eda_train_v2`, `outputs/hft_micro/preprocessing_stage0_v1` и соответствующем downstream output. Скрипт EDA — [`run_train_eda.py`](run_train_eda.py); повтор требует настоящих локальных данных и этих внешних путей.
