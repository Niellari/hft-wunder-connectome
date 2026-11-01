# H7: динамика trade features

**Статус: COMPLETE.** Утверждённый TRAIN-only census: 10,607 батчей по 20 000 строк; 211,089,907 rolling outputs. Один батч — одна независимая описательная единица. Кластеризация, all-pairs W1, targets, VALID и router не использовались.

## Вопрос и метод

Измерены row-transition update fraction и feature variation четырёх блоков `i0/i1 × dp/dv`, распределения восьми именованных dv-каналов по батчам и их marginal distribution shifts. [Официальные labels](https://wundernn.io/connectome/docs/data_overview): dp — trade-price features, dv — trade-volume features; точные преобразования и physical cadence неизвестны. Update не равен сделке. Сдвиг dv — feature-composition proxy, не состав участников.

Каждое окно W_t=(x[t−99],…,x[t]), t=99,…,19999: 100 raw rows, 99 внутренних разностей; 19 901 окно на батч. Outputs рассчитаны на всех `need_prediction=True`; `is_scored` не читался. Серии, достигающие левой границы окна, не интерпретировались как известные полные runs. Burst proxy не рассчитывался.

U=1 при любом exact изменении четырёх полей; Hamming counts сохранены отдельно. R=mean(U). V=mean standardized L2 increment, включая нули; V_active условен на U=1, V=R×V_active. RMS scale приращений оценён на противоположном fold и pooled i0+i1 по family/index. Нулевые scales исключаются из норм с отдельным учётом, без epsilon.

Для сырых уровней и разностей отдельно рассчитаны rolling mean/population variance через prefix sums. Для 200 неперекрывающихся окон на батч сохранены mean, variance, median, IQR, q10/q50/q90 как распределения внутри батча. Skew/kurtosis не рассчитывались. Траектории сжаты в 200 bins; они не являются независимыми наблюдениями.

## Обновления и вариация

Таблицы показывают q05/median/q95 **между батчами** для median соответствующей rolling metric внутри каждого батча; веса батчей одинаковы. Это описательные квантили, не confidence intervals.

| Metric | q05 | Median | q95 |
|---|---:|---:|---:|
| i0_dp_R | 0.030303 | 0.27273 | 0.64646 |
| i0_dv_R | 0 | 0.12121 | 0.40404 |
| i1_dp_R | 0 | 0.20202 | 0.53535 |
| i1_dv_R | 0 | 0.18182 | 0.64646 |

| Metric | q05 | Median | q95 |
|---|---:|---:|---:|
| i0_dp_V | 0.10731 | 0.88239 | 1.903 |
| i0_dv_V | 0 | 0.43156 | 1.6854 |
| i1_dp_V | 0 | 0.71673 | 1.8615 |
| i1_dv_V | 0 | 0.69203 | 2.3607 |

Внутрибатчевая изменчивость R: ниже median между батчами их IQR rolling update fraction. Она описывает изменение по row position, а не независимые повторные измерения режима.

| Metric | Median within-batch IQR |
|---|---:|
| i0_dp_R | 0.20202 |
| i0_dv_R | 0.16162 |
| i1_dp_R | 0.21212 |
| i1_dv_R | 0.24242 |

| Block | Windows with no feature updates |
|---|---:|
| i0_dp | 11.684% |
| i1_dp | 20.846% |
| i0_dv | 22.423% |
| i1_dv | 23.001% |

При отсутствии updates V_active не определён. Такие окна не означают доказанного отсутствия сделок.

R — доля row transitions, V — variation в фиксированной feature scale. Их отношения i0/i1 не являются отношениями trade rates/volumes. Общий scale обеспечивает сопоставимость представления, но не восстанавливает физическую шкалу.

Ниже q05/median/q95 **между батчами их внутренних median rolling i0/i1 ratio**. Внутри батча median берётся только по окнам с denominator>0; numerator=0 остаётся допустимым нулевым отношением. В одном батче нет допустимых окон, поэтому coverage 10 606/10 607. Это не отношение отдельно агрегированных median i0 и i1. Оконный coverage denominator>0 и категории рядом показаны отдельно; denominator-zero включает 0/0.

| Ratio | q05 | Median | q95 | Valid batches | Denominator>0 windows | Denominator=0 windows |
|---|---:|---:|---:|---:|---:|---:|
| dp_R_i0_over_i1 | 0.333333 | 0.962614 | 5.16667 | 10606/10607 | 79.1543% | 20.8457% |
| dp_V_i0_over_i1 | 0.279943 | 0.806312 | 5.10922 | 10606/10607 | 79.1543% | 20.8457% |
| dv_R_i0_over_i1 | 0.116883 | 0.5 | 4.3 | 10606/10607 | 76.9991% | 23.0009% |
| dv_V_i0_over_i1 | 0.106281 | 0.512449 | 4.70177 | 10606/10607 | 76.9991% | 23.0009% |

| Ratio | Both positive | Numerator zero | Denominator zero | Both zero |
|---|---:|---:|---:|---:|
| dp R | 75.3442% | 3.8102% | 12.9723% | 7.8734% |
| dp V | 75.3442% | 3.8102% | 12.9723% | 7.8734% |
| dv R | 69.0458% | 7.9532% | 8.5313% | 14.4697% |
| dv V | 69.0458% | 7.9532% | 8.5313% | 14.4697% |

Прямые отношения рассчитаны только при denominator>0; numerator=0 даёт нулевое отношение. Denominator=0 и 0/0 учтены отдельно. Эти доли pooled по всем output positions; одинаковое число окон на батч сохраняет равный вес батчей.

## Детальные распределения отношений dv между инструментами

Чтобы раскрыть форму распределений, рассмотрены два уровня: медиана отношения по допустимым rolling-окнам в каждом батче и пять квантилей отношения внутри каждого батча. В обоих случаях распределение затем сравнивается между батчами с равными весами. Допустимы только окна с denominator>0; нулевой numerator оставлен как ratio=0. Одного батча не хватило допустимых окон, поэтому в распределении батчевых медиан 10 606 значений.

| Отношение | Доля батчей с медианой >1 | >2 | >5 | Медиана | q75 | q90 | q95 | q99 | q99.5 | Максимум |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dv R | 31.7% | 20.3% | 3.1% | 0.500 | 1.588 | 3.154 | 4.300 | 7.000 | 8.333 | 15.417 |
| dv V | 33.7% | 22.8% | 4.1% | 0.512 | 1.737 | 3.597 | 4.702 | 7.582 | 8.938 | 17.984 |

У 167 из 10 606 батчей (1.57%) медианное отношение равно нулю и для R, и для V: в достаточной части допустимых окон числитель i0 не обновлялся, хотя знаменатель i1 был положительным. Это не исключение таких батчей и не означает, что все их окна равны нулю.

Дополнительно для каждого батча получены q05/q25/q50/q75/q95 отношения по окнам. В таблице ниже для каждого внутрибатчевого квантиля указаны q05/медиана/q95 **между батчами**:

| Метрика | Квантиль окон | q05 между батчами | Медиана | q95 между батчами |
|---|---:|---:|---:|---:|
| dv R | q05 | 0.000 | 0.000 | 1.063 |
| dv R | q25 | 0.000 | 0.245 | 2.383 |
| dv R | q50 | 0.117 | 0.500 | 4.300 |
| dv R | q75 | 0.294 | 0.941 | 7.750 |
| dv R | q95 | 0.744 | 2.667 | 16.667 |
| dv V | q05 | 0.000 | 0.000 | 1.242 |
| dv V | q25 | 0.000 | 0.241 | 2.641 |
| dv V | q50 | 0.106 | 0.512 | 4.702 |
| dv V | q75 | 0.255 | 0.946 | 8.407 |
| dv V | q95 | 0.631 | 2.822 | 18.006 |

Следовательно, правый хвост — не только несколько экстремальных батчей: уже типичный батч может иметь верхний квантиль window-ratio существенно выше 1, тогда как нижняя половина распределения часто содержит нулевые или малые отношения. Это указывает на смеси окон с разной относительной частотой/амплитудой изменений. Никакого физического смысла «объём вдвое меньше» из этих отношений не следует: V — стандартизованная вариация анонимизированных полей, R — доля переходов с их изменением.

График встроен в секцию «Detailed dv ratio distributions» [исследовательского ноутбука](../notebooks/experiments/H7_trade_feature_window_dynamics.ipynb).

## Распределения dv между батчами

Для каждого именованного канала построен inverse-ECDF профиль на 2048 midpoint quantiles. Reference для каждого evaluation fold — coordinate-wise median профилей **противоположного fold**, один голос на батч. Fold=row_group_index mod 2: размеры [5304, 5303]; это shuffled-storage split, не chronological validation. Оцениваемый батч и остальные батчи его fold в reference не входят.

W1-to-reference приближён quantile grid; ниже distance в единицах opposite-fold RMS приращений соответствующего dv-канала. Это retrospective характеристика полного 20 000-row батча, её нельзя выдавать за online feature из 100 строк. Coordinate-wise median profile минимизирует среднее grid-W1 до training батчей на выбранной сетке; это не усреднённый pooled market distribution.

| Channel | q05 | Median | q95 |
|---|---:|---:|---:|
| i0_dv0 | 0.019665 | 0.085427 | 0.34573 |
| i0_dv1 | 0.031058 | 0.11158 | 0.44856 |
| i0_dv2 | 0.027964 | 0.11092 | 0.44699 |
| i0_dv3 | 0.018844 | 0.084543 | 0.34225 |
| i1_dv0 | 0.039512 | 0.18601 | 0.50318 |
| i1_dv1 | 0.062775 | 0.23922 | 0.68179 |
| i1_dv2 | 0.055413 | 0.23531 | 0.65383 |
| i1_dv3 | 0.037527 | 0.18366 | 0.49239 |

Центральная часть распределений часто вырождена в plateau: IQR полного батча равен нулю у большинства батчей. Ниже доля таких батчей и median между батчами их channel median. Повторяющееся значение не объявляется физическим нулевым volume.

| Channel | Batch IQR=0 | Median of batch medians |
|---|---:|---:|
| i0_dv0 | 98.99% | 0.025322 |
| i0_dv1 | 97.09% | 0.025322 |
| i0_dv2 | 93.35% | 0.025322 |
| i0_dv3 | 99.05% | 0.025322 |
| i1_dv0 | 82.79% | 0.025322 |
| i1_dv1 | 77.72% | 0.025322 |
| i1_dv2 | 69.12% | 0.025322 |
| i1_dv3 | 84.08% | 0.025322 |

Восемь каналов не объединялись. Большой score означает отличие от типичного training-fold профиля в представлении данных; он не задаёт кластер и не идентифицирует участника. Дополнительно сохранены связи score с mean/median/IQR/variance полного батча; это ассоциации, не причинные объяснения.

## Rolling moments dv

Использованы **уже рассчитанные** outputs, без нового скана: mean и population variance сырых значений в 100-row окне и внутренних разностей в 99-transition окне. Таблица — q05/median/q95 между батчами их внутренних median rolling moment. Единицы mean — единицы анонимного feature, variance — их квадрат; здесь нет normalization к physical volume. Каждое имя канала сохранено отдельно. Числа уровней и разностей не объединяются.

| Channel | Sample type | Moment | q05 | Median | q95 |
|---|---|---|---:|---:|---:|
| i0_dv0 | raw | mean | -0.0119914 | 0.0253222 | 0.0752018 |
| i0_dv0 | raw | population_variance | 0 | 0.239753 | 1.07363 |
| i0_dv0 | within_window_difference | mean | 0 | 0 | 0 |
| i0_dv0 | within_window_difference | population_variance | 0 | 0.677027 | 2.96527 |
| i0_dv1 | raw | mean | 0.0253222 | 0.0766052 | 0.215249 |
| i0_dv1 | raw | population_variance | 0 | 0.204795 | 0.871203 |
| i0_dv1 | within_window_difference | mean | 0 | 0 | 0 |
| i0_dv1 | within_window_difference | population_variance | 0 | 0.349303 | 1.61145 |
| i0_dv2 | raw | mean | -0.265284 | -0.0142997 | 0.0427515 |
| i0_dv2 | raw | population_variance | 0 | 0.208081 | 0.859367 |
| i0_dv2 | within_window_difference | mean | 0 | 0 | 0 |
| i0_dv2 | within_window_difference | population_variance | 0 | 0.350558 | 1.58532 |
| i0_dv3 | raw | mean | -0.00370561 | 0.0253222 | 0.0760316 |
| i0_dv3 | raw | population_variance | 0 | 0.249065 | 1.10531 |
| i0_dv3 | within_window_difference | mean | 0 | 0 | 0 |
| i0_dv3 | within_window_difference | population_variance | 0 | 0.707712 | 3.10504 |
| i1_dv0 | raw | mean | -0.0983431 | 0.0228917 | 0.0379883 |
| i1_dv0 | raw | population_variance | 0 | 0.42362 | 1.54891 |
| i1_dv0 | within_window_difference | mean | 0 | 0 | 0 |
| i1_dv0 | within_window_difference | population_variance | 0 | 1.12816 | 4.09686 |
| i1_dv1 | raw | mean | 0.0253222 | 0.0708257 | 0.355201 |
| i1_dv1 | raw | population_variance | 0 | 0.355107 | 1.20693 |
| i1_dv1 | within_window_difference | mean | 0 | 0 | 0 |
| i1_dv1 | within_window_difference | population_variance | 0 | 0.538717 | 2.29099 |
| i1_dv2 | raw | mean | -0.498989 | -0.0755176 | 0.0253222 |
| i1_dv2 | raw | population_variance | 0 | 0.34867 | 1.13089 |
| i1_dv2 | within_window_difference | mean | 0 | 0 | 0 |
| i1_dv2 | within_window_difference | population_variance | 0 | 0.54206 | 2.18302 |
| i1_dv3 | raw | mean | -0.0614318 | 0.0253222 | 0.0379883 |
| i1_dv3 | raw | population_variance | 0 | 0.435624 | 1.61268 |
| i1_dv3 | within_window_difference | mean | 0 | 0 | 0 |
| i1_dv3 | within_window_difference | population_variance | 0 | 1.16505 | 4.27834 |

Mean внутренних разностей телескопируется в (x[t]−x[t−99])/99: его нулевая медиана не означает нулевой variance. В ноутбуке показаны распределения этих per-batch median и 200-bin траектории median между батчами отдельно для raw/difference mean/variance. Плоский средний профиль по row position не исключает изменчивости внутри отдельных батчей. Перекрывающиеся окна не становятся независимыми наблюдениями.

## Локальные сдвиги распределений

W1 рассчитан точно между соседними **неперекрывающимися** 100-row окнами: 200 окон и 199 сравнений на батч. Для уровней сравниваются выборки 100/100, для внутренних разностей — 99/99. Переход через границу окна в распределения разностей не включается. Оба окна используют один scale. Таблица — median между батчами их внутренних median W1.

| Channel | Raw W1 | Difference W1 |
|---|---:|---:|
| i0_dv0 | 0.079713 | 0.15225 |
| i0_dv1 | 0.11837 | 0.13908 |
| i0_dv2 | 0.11436 | 0.13767 |
| i0_dv3 | 0.078574 | 0.1402 |
| i1_dv0 | 0.13281 | 0.20953 |
| i1_dv1 | 0.19425 | 0.19046 |
| i1_dv2 | 0.18239 | 0.18599 |
| i1_dv3 | 0.13036 | 0.20091 |

W1 — marginal distribution-shift diagnostic: он теряет порядок событий. Отличия сырых уровней могут быть сдвигом расположения распределения, а не изменением dynamics. Для утверждения о повторяющихся режимах нужны отдельные calibration/null и recurrence проверки; здесь их нет.

## Secondary common-mode

c=mean(22 p), E_common=22(Δc)^2. Сохранены rolling mean/median E и отдельно signed Δc mean/median; energy не содержит направления. Проверено разложение total energy на common/contrast/residual; сохранены внутри-батчевые Pearson associations E_mean с R/V и их equal-batch summaries. Общий компонент не использован как gate; его coverage не объявлялся заранее сильным движением.

В 11 батчах i1 суммарная энергия изменений всех 22 p-features равна нулю (подтверждено сохранёнными агрегатами). Common-energy share и ассоциации с постоянной E_common в этих батчах не определены; finite common-share coverage i1 — 10 596/10 607 батчей. Это отсутствие изменений наблюдаемых p-features, не утверждение об отсутствии рыночной активности.

## Проверки и provenance

- Источник: `ANABOL_TRAIN_PATH`, утверждённый TRAIN из `data1`; bytes=29240219011; SHA256 `4a7756449a4bcf272cf715bb405a2152987041605f6c1cce650243ab2abf4e81`. До/после совпали size, mtime и SHA256.
- Проверены row groups, seq uniqueness, step order 0…19999, need_prediction mask, float32 feature types. Nonfinite=0; zero scales=0.
- Проверены Hamming accounting, число outputs и V=R×V_active; max absolute error=8.88e-16.
- Prefix moments сверены с direct real-window mean/variance; max normalized error=5.8e-11. Energy identity max normalized error=8.78e-16.
- Post-review validation исправлена: прежние first-128 sorted candidate pairs были смещённой выборкой и проверяли pairwise empirical W1, а не основной score. Старые CSV/summary/code/config/report/notebook сохранены в `audit/post_review_validation_revision/`.
- Новый sample: **207 реальных батчей**, 1656 channel-reference сравнений; uniform random 64 батча из каждого fold (128 суммарно), плюс per-fold/channel low/high score extremes. Сортировка применяется только для порядка IO, не для выбора random sample. Всего по folds: [101, 106].
- Для каждого выбранного батча exact 1D W1 вычислен между полной empirical выборкой из 20 000 значений и **его сохранённым other-fold median profile**, трактуемым как uniform 2048-atom reference. Сравнение midpoint-grid score использует тот же reference и тот же opposite-fold scale. Проверено совпадение quantile-профилей выборочно прочитанных source columns с сохранёнными профилями.
- Absolute standardized error, все выбранные случаи: median=0.000159982, q95=0.00047355, max=0.000732877. Только uniform random часть: q95=0.000478379, max=0.000732877; relative error q95=0.00845478 при exact W1>0. Ошибки per channel и отдельные extreme-case summaries сохранены в summary.
- Эта проверка подтверждает точность empirical→**фиксированного сохранённого reference** на выбранных случаях. Она не проверяет discretization error относительно гипотетического exact median profile на всех 20 000 quantile coordinates. Числа не являются гарантией для всех батчей; relative error чувствителен к малому exact distance.
- Full-TRAIN-run code SHA256 `e3ff1661e69dfbd8d8518c8c60324e4a01403b28961b361deccad43f201571c1`; YAML SHA256 `3251cbbd0c2d851481b6e59409a95684243d1f9c7e97dc7e8a9c593a33bcf3f0`. Runtime: Python 3.12.2; {'numpy': '1.26.4', 'pandas': '2.1.4', 'pyarrow': '16.1.0', 'scipy': '1.13.1', 'yaml': '6.0.1'}.
- Current validation/reporting code SHA256 `65889e1983d1c2cbb9783dcda98bb124f5cbb175cfafacdfaa55c4170c10f93f`; current YAML SHA256 `5ae29fc4c9c16693cc6f2d3d6aac0c1a1bc139d65a8d1aa9f0ba82de44b4a03c`. Full-TRAIN-run hashes выше сохранены отдельно; rolling/full-batch metric aggregates не пересчитывались. Audit: `validation_revision.json`; SHA256 `batch_profiles.npz` и `window_aggregates.npz` до/после correction совпали. Source size/mtime неизменны; полный TRAIN повторно не сканировался и его полный hash не перечитывался.
- Selective validation выполнена code SHA256 `cf5d94472c8254b32b06050f3799158ed885520b331fd837bc2e227ddc517d04`; точный source сохранён как `audit/post_review_validation_revision/selective_validation_executed_script.py`. После неё добавлена выдача новых reporting fields непосредственно в основной run, чтобы свежий запуск создавал все поля, нужные ноутбуку; numerical aggregates и validator не менялись.
- Первый pass завершился за 77.9s, затем validation loader остановился из-за отсутствующих dv columns в read list. Причина исправлена; recovery проверил те же source/config/profile hashes и fold IDs. Повторного pass1 не было. Original pass1 code SHA256 `5c290dde723511e6a81d267004b847f5c0fa2c1fbe37b4604b550b94e79747e6`; recovery/progress metadata — `recovery.json`. Методология не менялась.
- Время восстановленного run: 1121.6s; pass2 с записью/завершающим fingerprint: 1101.6s. Это не полное wall time от начала первого запуска.

## Артефакты и воспроизведение

Код: [script](../scripts/research/h7_trade_feature_window_dynamics.py); [YAML](../notebooks/configs/h7_trade_feature_window_dynamics.yaml); [ноутбук](../notebooks/experiments/H7_trade_feature_window_dynamics.ipynb). Локальные игнорируемые агрегаты: `data/outputs/H7_trade_feature_window_dynamics/`: `batch_profiles.npz`, `window_aggregates.npz`, `batch_dv_W1.csv`, `quantile_W1_validation.csv`, `summary.json`, `recovery.json`, `validation_revision.json`, `audit/`, figures.

Из корня репозитория при заданном `ANABOL_TRAIN_PATH`: `python participants/anabol/scripts/research/h7_trade_feature_window_dynamics.py`. Код отказывается перезаписывать существующий output. `--resume-profiles` предназначен для документированного восстановления до pass2, с проверкой hashes. Ноутбук читает только готовые outputs и не запускает TRAIN scan.

## Вывод

На полном TRAIN наблюдаются различия частоты обновлений trade features и распределений dv между батчами. Median out-of-fold W1 составляет 0.0845–0.1116 для i0 и 0.1837–0.2392 для i1 в общей по инструментам feature scale; это расстояние от собственного типичного профиля соответствующего канала. Их величина описана относительно out-of-fold типичного quantile-профиля; это не тест числа режимов. Ни участники, ни физические объёмы, ни пригодность router не идентифицированы.

Числа характеризуют feature representation. Нет теста stationarity/null, bootstrap confidence intervals, значимости кластеров, directional trade-flow, participant attribution или trading usefulness. Соседние rolling окна зависимы; row position не является clock time. Никаких Git stage/commit/push, README/CHANGELOG и чужие файлы не менялись; post-review исправлены только собственные H7 artifacts. Дальнейший эксперимент выбирает пользователь после review.
