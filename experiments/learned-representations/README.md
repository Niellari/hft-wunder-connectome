# Помогают ли обучаемые представления по сравнению с простыми контролями?

## Коротко

Wave 5 завершила 16 проверенных конфигураций learned/engineered representations. Наибольшая точка — PCA-control `X03_PCA` (**0.369101**), а не learned вариант. После 10 000 парных bootstrap и Bonferroni-поправки ни один результат не даёт устойчивого доказательства преимущества learned representation. Эти результаты не являются независимой валидацией.

## Что проверяли

Все представления добавлялись к F2-B. `X01` — причинные lead–lag и cross-products агрегированных изменений `i1`/`i0`, с контролем перемешанной в пределах последовательности истории. `X02` — заранее выбранные conditional interactions между выходами feature-модулей, с контролем только main effects. `X03` — train-only прототипы причинных temporal embeddings, с PCA-контролем. `X04` — past-only адаптивная нормировка относительно недавней median/IQR или масштаба шума, с static control. `S06` — masked DeepSets для 11 токенов стороны с PCA той же ширины. `L01` — train-only encoder для masked/current-next observable features, frozen latent против PCA. `L02` — causal contrastive Conv-128 против frozen-random encoder. `L03` — сжатый temporal dictionary: проекция F2 и причинные свёртки против PCA.

Названия групп и токенов технические: они не доказывают физическую семантику анонимизированных колонок.

## Протокол и проверка

- F2 scaling-B: seed 42, 512 train-последовательностей × 1 024 train-строки, неизменяемый dev из 32 последовательностей; protected holdout не читался.
- F2-B = **0.364161940373143 Global WP**. У каждого валидного run были две модели, aligned `dev_predictions.npz`, `metrics.json` и independent `GlobalAccumulator` rescore; learned runs также имели encoder/control и train/dev representations.
- `X03` означает исправленный retry: старая soft-assignment попытка численно некорректна и исключена. `L01` означает изолированный retry; первая попытка упала из-за удержанной CUDA allocator памяти encoder и исключена.
- Bootstrap: 10 000 последовательностно-кластерных resamples, seed 42; Δ сохраняет парность candidate/control predictions.

## Все валидные запуски

| Вариант | Global WP | Δ F2-B | Δ к matched control |
| --- | ---: | ---: | ---: |
| X01 | 0.363526 | −0.000636 | +0.000372 vs X01_SCRAMBLED |
| X01_SCRAMBLED | 0.363154 | −0.001008 | control |
| X02 | 0.365987 | +0.001825 | −0.002576 vs X02_COMPONENTS |
| X02_COMPONENTS | 0.368563 | +0.004401 | control |
| X03 (retry) | 0.358290 | −0.005872 | −0.010811 vs X03_PCA |
| X03_PCA | 0.369101 | +0.004939 | control; максимальная точка |
| X04 | 0.359767 | −0.004395 | +0.007218 vs X04_STATIC |
| X04_STATIC | 0.352549 | −0.011613 | control |
| L03 | 0.364452 | +0.000290 | −0.004537 vs L03_PCA |
| L03_PCA | 0.368989 | +0.004827 | control |
| S06 | 0.365067 | +0.000905 | −0.001706 vs S06_PCA |
| S06_PCA | 0.366772 | +0.002610 | control |
| L01 (retry) | 0.365471 | +0.001309 | −0.000765 vs L01_PCA |
| L01_PCA | 0.366236 | +0.002074 | control |
| L02 | 0.361195 | −0.002967 | +0.001854 vs L02_RANDOM |
| L02_RANDOM | 0.359342 | −0.004821 | control |

| Контраст | Δ WP | 95% CI | Вывод |
| --- | ---: | --- | --- |
| X01 − scrambled | +0.0003715 | [−0.0002262, +0.0009994] | Неубедительно. |
| X02 − components | −0.0025762 | [−0.0137812, +0.0056033] | Неубедительно. |
| X03 − PCA | −0.0108110 | [−0.0236993, −0.0016056] | Номинально в пользу PCA, не family-wise robust. |
| X04 − static | +0.0072179 | [−0.0019485, +0.0186689] | Намёк, но неустойчиво. |
| L03 − PCA | −0.0045370 | [−0.0081451, −0.0011294] | Номинально в пользу PCA, не family-wise robust. |
| S06 − PCA | −0.0017056 | [−0.0098373, +0.0051252] | Неубедительно. |
| L01 − PCA | −0.0007646 | [−0.0048362, +0.0039914] | Неубедительно. |
| L02 − random | +0.0018535 | [−0.0051290, +0.0104910] | Неубедительно. |
| X03_PCA − F2-B | +0.0049391 | [−0.0005125, +0.0120896] | Перспективная точка, неустойчиво. |

## Что делать с результатом

Не развивать S06/L01 как преимущество над PCA, L02 как production-candidate или исходные X03/L03, поскольку controls не поддержали такие выводы. Разумные будущие кандидаты — PCA paths X03_PCA/L03_PCA и ограниченная hypothesis dynamic-vs-static X04, но только на заранее зафиксированном новом sequence-level validation split.

## Ограничения и provenance

Выбор после 16 запусков создаёт winner-selection bias, а 32 коррелированных фрагмента оставляют широкие интервалы. Внешние artifacts не публикуются: `outputs/hft_micro/wave5_v1/wave5_closure.json`, models, predictions, encoder state и controller logs. Исторический continuity ledger `research/hft_micro/wave5_ledger.json` не переносится как канонический источник: machine-readable результаты сохранены в [`experiments/runs.jsonl`](../runs.jsonl). Исходная pre-registration идей — в [`../market-data-structure/run_preprocessing_stage0.py`](../market-data-structure/run_preprocessing_stage0.py).
