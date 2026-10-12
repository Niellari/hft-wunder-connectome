# Anabol: дизайн исследования состояния и признаков

Дата: 2026-10-12. Статус: **письменный дизайн на согласование**. Это результат исследования контрактов и литературы, а не отчёт о вычисленных зависимостях. Анализ данных, обучение, установка окружения проекта и проверки реализации не выполнялись. Документ предназначен для исследователя, архитектора, аналитика и строгого рецензента.

## Цель и решения

Создать рабочую область `participants/anabol` для предобработки, инженерии признаков, статистического и стохастического исследования Connectome. Получить компактное состояние, доступное на текущем шаге, и проверить его пользу для обеих целей на новых батчах. Исследовать `a0..a7`, связи X↔Y, X↔X, t0↔t1, ковариации и PCA. Позднее, при наличии доказательств, включить обучаемую общую структуру целей в локальную модель.

Пользователь задал область изменений только `participants/anabol`, PCA и последовательность «исследователь → архитектор → строгий критик». Выбор NumPy ridge, размеры пилотов, сетки и ограничения ресурсов ниже — **предложения архитектора**, не согласованные пользователем значения. Базовая альтернатива — сразу расширять GRU; она требует больше вычислений и затрудняет отделение пользы представления от гибкости модели. Предлагаю сначала простой контролируемый estimator. Отрицательный результат ridge ограничен этим классом моделей и не исключает нелинейный сигнал.

Успех: воспроизводимый протокол; проверенные причинно доступные преобразования; прирост средней глобальной WP с раскрытыми результатами каждой цели и неопределённостью либо обоснованный отказ от ненужного преобразования. Компактность при сопоставимом качестве также полезна. Ошибки, недопустимые даже при высоком score: утечка будущего, выбор по официальному validation, некорректные маски, изменённый raw-контракт, экономические выводы из неподтверждённой семантики.

## Контракт и границы

Батч — один `seq` до 20 000 строк; фактический `SequenceBatch.validate()` требует ровно 20 000. Чанк — часть батча. `seq_ix` используется для идентичности, разбиения и reset, не как предиктор и не как календарь. Батчи объявлены независимыми; обменность между режимами остаётся предпосылкой оценки.

Ядро требует 112 float32-признаков в порядке `hft.utils.FEATURE_COLUMNS`; GRU тоже жёстко принимает 112. Анонимные p/v/dp/dv/a не дают настоящих цен, положительных объёмов, временной шкалы или горизонтов целей. Индекс p не означает глубину и порядок цен. Не сортировать «стакан», не вычислять физические spread/microprice/OFI/доходности/P&L; не объявлять коинтеграцию и торговый арбитраж установленными. Числовые контрасты допустимы под нейтральными именами и с абляцией.

Локальная модель принимает исходный `SequenceBatch`; внутренний transform формирует N-мерный вектор для собственного estimator. Внешний `BasePredictor.predict_step` сохраняет `(112,) → (2,)`, `reset()` начинает новый батч. Predictor создаёт независимый снимок fitted-параметров. Можно пользоваться `BaseModel.predict`, `PredictionBatch`, `evaluate` и `GlobalAccumulator`, когда их контракты совпадают. Локальный выбор row groups не изменяет ядро. Ни shared GRU, ни общие train/loader/export/submission не объявляются совместимыми с N-мерным входом или локальными артефактами: `load_model` сейчас понимает kind gru. При наследовании BaseModel локальный fit сохраняет signature с `training: TrainingConfig`, но принимает общий объект только как совместимый аргумент; λ, sampling и transform-настройки находятся в локальном resolved research config/конструкторе и не проходят через GRU-oriented `TrainingConfig.from_config`. Неиспользуемые GRU-настройки не изображаются активными; точную привязку фиксирует implementation plan. Для локального артефакта нужен локальный загрузчик; ONNX и submission — отдельный последующий дизайн.

Все repo-записи остаются в области anabol; `src/hft`, общие конфиги, зависимости, данные и чужие участники только читаются. Ядро не импортирует anabol, anabol не импортирует чужих участников. Push/PR/merge не входят в задачу. Существующие изменения сохраняются. Перед будущими записями и Git-операциями повторяется проверка корневого AGENTS.md.

[Навык brainstorming](https://github.com/obra/superpowers/blob/main/skills/brainstorming/SKILL.md) разрешает исследование и письменный дизайн, но требует: “Nothing gets built until your human partner approves the full description”. Поэтому сейчас разрешены документы; реализация, executable scaffold и установка окружения ждут согласования этого дизайна. Следующий этап после согласования — writing-plans, а не непосредственное обучение.

## Разбиение и выборка

Официальные `data/valid.parquet` и `data/valid_mask.parquet` **не используются в исследовании**: ни метрики/метки, ни распределения X для настройки. Общий train используется без копирования. Только после фиксации одного кандидата и завершения внутреннего подтверждения предусмотрено одно финальное официальное сравнение кандидата и зафиксированного baseline.

Предлагаю один TRAIN manifest: случайная перестановка всех row groups с seed=1729, затем независимое от порядка чтения разбиение 60% discovery-fit, 20% tuning, остаток confirmation. Числа при 10 607 батчах: 6 364/2 121/2 122. Идентификаторы проверяются по служебной колонке без чтения целей; сохраняются соответствие rowgroup↔seq_ix, seed, идентификатор/схема/размер/mtime исходного файла и границы ролей. Изменение файла инвалидирует manifest. Дублированные IDs или неполные батчи вызывают остановку. Rowgroup reading order может сортироваться ради IO, но membership остаётся случайным. `max_sequences=N` ядра читает префикс и не реализует такую выборку.

| Ступень, предложение | Батчи fit/tuning/confirmation | Разрешённое решение |
|---|---:|---|
| Пилот 16 | 12/4/0 | Корректность, численность и стоимость. Никаких заявлений о надёжном приросте |
| Разведка 64 | 48/16/0 | Карты зависимостей, ограниченный выбор вариантов; confirmation закрыт |
| Подтверждение 256 | 144/48/64 | Сначала настройка на 144/48, затем freeze ровно одного кандидата и baseline; только после этого открыть 64 |

В едином manifest подмножества fit строго вложены 12⊂48⊂144, tuning — 4⊂16⊂48, а 64 confirmation не пересекаются ни с одной из этих групп; они выбраны по отдельным зафиксированным перестановкам своих ролей. Confirmation не читается даже для предварительной карты X. Первая кампания H0–H5 имеет ровно одну confirmation-попытку одного кандидата против baseline. Раннее раскрытие расходует эти батчи и делает подтверждение кампании недействительным. После провала baseline сохраняется, кампания завершается inconclusive/rejected; новые идеи остаются exploratory. Свежие закрытые батчи сами по себе не разрешают новый статус «подтверждено»: до отдельной согласованной кампании нужен заранее определённый multiplicity/sequential protocol с семьёй проверок, максимумом попыток и учётом всех прежних неудач в error budget. Размер confirmation и правило остановки фиксируются до просмотра score; увеличивать confirmation до появления нужной значимости запрещено. Расширение до большого TRAIN зависит от измеренных времени/памяти и новых вопросов, не запускается автоматически.

Предлагаю 512 случайных строк без возвращения на батч для первичных covariance/ранговых карт и 1 024 строки `need_prediction` для ridge-fit, seeds зависят от run/батча. Covariance X↔X по всем шагам и score-oriented X↔Y по `need_prediction` ведутся отдельно; выборки и число строк сохраняются. Эта оценка приблизительная. Scaler может использовать все X fitting-батчей; PCA использует заранее оговорённые 512 X-строк fitting-батчей. При абляциях одна и та же выборка. Для динамического признака сначала проигрывается весь батч, затем отбираются fitting-строки. Holdout-score всегда вычисляется на всех разрешённых строках выбранных батчей.

Discovery-гипотезы можно искать по fit-группе. Hyperparameters выбираются по tuning; confirmation ничего не подбирает. Grouped CV нужна для target-residual исследования: три folds внутри discovery-fit, целые батчи в одной роли. Scaler, PCA, top-k/ranking и любой supervised transform заново fit на training-батчах fold. Нельзя делать отбор на всех labels, а затем показывать «CV». Официальный validation не передаётся в inner fit; общая точка train с default validation path здесь не запускается.

## Статистика и метрика

Для X↔X, X↔Y и Y↔Y сохранить число строк/батчей, моменты, Pearson, Spearman на ограниченной выборке, marginal распределения и неопределённость. Показать raw и clipped Y. Spearman ранжируется на выбранной pooled-выборке с обработкой ties; вариант по батчам маркируется отдельно. Строковые iid p-values не публикуются.

Невзвешенную pooled covariance разложить на within и between: `Cov(X,Y)=Σ π_b Cov_b + Cov_π(μ_Xb,μ_Yb)`, где `π_b=n_b/Σn_b`. Для каждого target-specific веса `w_k=abs(clip(t_k,-2,2))` доли равны `W_bk/ΣW_bk`. Сохранять межбатчевую поправку средних при объединении, не усреднять независимо центрированные covariance. Полное батчевое центрирование разрешено для описания within, запрещено как онлайн-признак. Межбатчевую компоненту не удалять автоматически: она участвует в global score.

Для X↔Y — отдельные weighted descriptive views для t0 и t1; для X↔X — unweighted default и при необходимости отдельные target-weighted карты; для t0↔t1 — unweighted и две явно помеченные weighted карты. Общего «официального веса двух целей» нет. Корреляция признака с Y описывает связь, коэффициент ridge — модельную диагностику, retrained ablation — добавочную предиктивную ценность. Они не взаимозаменяемы и не доказывают экономическую причинность.

TRAIN-score — диагностическая WP на `need_prediction`; `is_scored` TRAIN отсутствует. Официальный score использует `need_prediction & is_scored`. В обеих процедурах внутри метрики отдельно `y=clip(t,-2,2)`, `p=clip(pred,-2,2)`, `w=abs(y)`; объединяются моменты **всех** выбранных строк всех батчей, затем вычисляются две глобальные WP и их среднее. Среднее batch-score не заменяет global. Исходные сохранённые targets/predictions остаются неизменными вне расчёта метрики; нулевой вес/дисперсия маркируются и обрабатываются согласно scorer.

На каждый holdout-батч/кандидат/цель сохраняются float64 `W, mean_y, mean_p, M2_y, M2_p, cross` и mask counts. Предлагаю 1 000 paired bootstrap-реплик целых батчей: одинаковые multiplicities для обоих кандидатов; moments повторно объединяются, вычисляется Δglobal WP. Полные predictions не сохраняются. Интервал условен на уже обученных моделях; устойчивость обучения оценивается отдельными grouped folds, не выдаётся за bootstrap-variance.

Гипотезы и число просмотренных variants фиксируются до confirmation. Пилотные корреляционные интервалы исследовательские. Если понадобятся формальные p-values, нужны валидный batch-level null с оговорённой обменностью и заранее выбранная familywise/BY-поправка; обычный iid Pearson-test и механический BH для произвольной зависимости недостаточны. Первое подтверждение одного frozen кандидата уменьшает selection bias, но не гарантирует перенос на скрытый тест.

## Локальная модель и состояние

Минимальная база — standardized X, intercept и NumPy ridge с двумя выходами; raw targets и unweighted MSE. Gram/cross-product накапливаются в float64, intercept не штрафуется; objective `mean squared error + λ||B||²` фиксирует смысл λ независимо от числа fitting-строк. Начальная λ=0.1, tuning лишь {0.001,0.1,10}. На каждое представление используется та же сетка из трёх λ. PCA8/16/32 даёт девять k×λ сочетаний против трёх у raw112: дополнительный поиск размерности явно учитывается в hypothesis/trial ledger и не называется равным суммарным tuning budget. После tuning на confirmation сравнивается только один выбранный PCA/state-кандидат с baseline. Почти нулевой scale заменяется безопасным значением по фиксированному порогу; нечисловые значения и несовпадение feature order не пропускаются молча. Раннее rank-one ограничение, supervised whitening и weighted loss в базу не добавляются.

Fit только на fitting-части TRAIN: scaler, feature list/order, signed-log scale/quantiles при их исследовании, PCA mean/basis, estimator coefficients. Эти параметры freeze до transform holdout. Target-derived веса допустимы в отдельном training objective, но никогда не доступны runtime. Состояние transform содержит только прошлые/текущие X, не истинные прошлые t0/t1, `is_scored` или seq_ix-предиктор.

Точная конвенция предлагается такая: статический `z_t` — standardized raw112 или PCA k; первый шаг задаёт previous=z_t, EMA=z_t, delta=0. Далее `delta=z_t−previous`, `m_h,t=(1−α_h)m_h,t−1+α_h z_t`, `α_h=1−exp(−ln2/h)`. Выход строится из текущего z, delta и текущих EMA; previous обновляется после вычисления delta. Уровни h=8/64 — масштабы **в строках**, не секунды и не горизонты целей. Конкретный компактный кандидат при k=16 — `[z,delta,m8,m64]`, 64 числа; сначала сравнивается snapshot, затем +delta, затем +две EMA. State обновляется на всех шагах, включая 99 прогревочных и нескорируемые. Reset только на новом батче, не на границе чанка. Production callback во время прогрева возвращал бы None после update; BasePredictor для внутренней оценки возвращает два finite числа на каждом шаге.

PCA: mean/scale, float64 sampled covariance fitting-X, симметричная NumPy eigendecomposition, k∈{8,16,32}; без target weighting и whitening. Выбор k определяется tuning WP/стоимостью, не долей объяснённой дисперсии. Сравнение базисов — по проекторам/подпространствам, не знакам loadings. При близких eigenvalues допускаются повороты. Если размерность уменьшает качество, low-variance сигнал сохраняется в raw baseline.

Локальный артефакт — JSON manifest + resolved YAML + NPZ числовых параметров без pickle. Manifest включает raw112 feature order, target order, transform/state convention, fit provenance, split IDs, schema version, λ/k/h и результат выбора. Непустой run/artifact не перезаписывается. Predictor после load не требует обучающих labels и начинает с пустого состояния.

## Исследовательская дорожная карта

Все строки ниже — гипотезы. До запуска неизвестны корреляции, signal/noise и прирост.

| Гипотеза | Тест, метрики и маски | Исход и допустимый смысл | Следующее решение |
|---|---|---|---|
| H0: есть переносимый числовой сигнал | Проверка схемы/распределений; три карты; raw112 ridge; TRAIN need_prediction; заранее заданные discovery/tuning controls | High fit/low grouped score: overfit/shift/ошибка; стабильный holdout: сигнал доступен этому estimator | При ошибках protocol STOP; иначе frozen baseline |
| H1: a добавляют информацию | Диапазоны, ties/нули/скачки/ACF каждого a; X/Y maps; retrain 112 vs 104 без a vs a-only; paired ΔWP0/1/mean | a-only хорош, removal≈0: замещаемая информация; removal хуже: добавочная информация; near-deterministic Y: аудит выравнивания | При сомнении сохранить a; экономический смысл не присваивать |
| H2: i1 помогает i0 | После карты — retrain без всей группы i1 с тем же budget, holdout и маской | Δ>0 для полного набора: i1 содержит дополнительный доступный сигнал; потеря полного набора может быть регуляризацией | Проверить устойчивость; удалять группу только после подтверждения |
| H3: preprocessing стабилизирует хвосты | Mean/std против одной signed-log альтернативы; train-fit scale; квантили/clip-rate и ΔWP | Улучшение: полезное изменение представления; ухудшение: хвосты могли нести сигнал | Сохранить минимальный вариант; winsorization только отдельной поздней абляцией |
| H4: PCA сжимает без потери | Raw112 vs PCA8/16/32, одинаковый ridge budget; spectrum/subspace stability, ΔWP и время | Variance высока, WP ниже: variance не signal; паритет: полезное сжатие; gain: регуляризация-кандидат | Выбрать один k на tuning и подтвердить; при потере raw остаётся |
| H5: прошлые X дополняют snapshot | Snapshot vs +delta vs +EMA8/64; full causal replay, ACF и regime/часть батча diagnostics | Устойчивый Δ: history помогает; только training gain: overfit; ноль: избыточно этому estimator | Минимальное полезное состояние в H0–H5; сложную динамику отложить |
| H6: цели имеют обучаемую общую структуру | Отдельная согласованная кампания после H0–H5: raw/clipped Y maps, grouped OOF residual covariance, независимые головы vs rank-one/shared representation | Y-связь без residual-связи: общий объяснимый signal; residual-связь: также возможен непредсказуемый общий noise; model Δ решает | Joint-модель только после отдельного multiplicity-aware подтверждения; до него exploratory |
| H7: факторные остатки дают полезную innovation | Отдельная будущая кампания: PCA factors vs +numerical projection residual/AR(1) innovation, параметры TRAIN-only; stability и heldout ΔWP | Mean-reversion X без ΔY: модель динамики без predictive пользы; Δ>0: полезный числовой признак | До отдельного подтверждения residual exploratory; торговый P&L не выводить |

Для H6 общая raw target covariance сама по себе не основание компонента. Одинаковый unconstrained ridge на `YB` с обратимым B и последующим B⁻¹ даёт прежние predictions; такая ротация не эксперимент улучшения. Возможная joint-модель меняет реальное ограничение — например rank-one shrinkage — и оценивается против независимых голов с теми же X. Residual-head с входом prediction другой головы обучается на grouped OOF predictions; истинная цель, даже лагом, не входит в inference. Shared GRU уже имеет общую память и две головы; новое covariance-loss не гарантирует пользу для двух разных target-specific WP.

Рыночные методологии дают источники гипотез, а не расшифровку features. Из факторного статистического арбитража переносится принцип «фактор + числовой residual + causal deviation». OU/half-life — лишь условная модель в строках после проверки устойчивости; ACF не доказывает стационарность. Forward Kalman может быть поздним контролем после EMA; smoothing с будущим запрещён. Не создавать эти модули заранее.

### Принятие и остановка

Предлагаю для единственного confirmation первой кампании H0–H5: средняя ΔWP положительна с нижней границей paired 95% bootstrap CI>0; обе наблюдаемые ΔWP неотрицательны; завершён аудит причинности, выравнивания и discovery/tuning-контролей без обнаруженного нарушения; fit provenance и ресурсные ограничения соблюдены. По каждой цели раскрыть CI, включая неопределённость отрицательного эффекта. Это правило выбора, а не универсальный тест научной значимости. До открытия confirmation фиксируются comparator, кандидат, rule, bootstrap seed и run IDs. Если CI пересекает ноль — «неопределённо», не «методы эквивалентны»; baseline остаётся. Для заявления о паритете сжатия понадобится отдельно зафиксированная допустимая потеря WP и ресурсная выгода; пока такого пользовательского допуска нет, снижение размерности не принимается только по nonsignificant difference.

Отрицательные контроли выполняются только на discovery-fit/tuning, с теми же sampling/mask и frozen baseline λ, без нового поиска hyperparameters. Предлагаю заранее фиксировать три контрольных seed: 1730/1731/1732 и ровно три повторения noise/shuffle на стадии 144/48; никаких дополнительных попыток по результату. Константный прогноз — sanity check: GlobalAccumulator должен дать WP=0 по каждой цели, а не эмпирический тест отсутствия signal. Noise-added comparator: baseline на настоящих X против того же ridge на X плюс один независимый стандартизованный шумовой столбец; сообщить paired Δ, колебания между тремя seeds и стоимость. Noise-added model сохраняет настоящий сигнал, её положительный абсолютный score допустим; положительный Δ может быть шумом отбора или изменением regularization, а не доказательством утечки. Дополнительный noise-only контроль использует только intercept и этот шумовой столбец; comparator — constant predictor, report содержит абсолютную WP и Δ к нему. Для shuffle обе target-траектории переставляются совместно целыми батчами и отдельно внутри fit и tuning ролей; модель fit на fitting X с донорским fitting Y и оценивается на tuning X с независимой донорской tuning Y. Сохраняется внутрибатчевая структура и общий эффект step_in_seq; положительная shuffled WP может отражать общий дрейф по шагам. Сообщить её рядом с matched unshuffled baseline и Δshuffle−baseline по той же маске; для трёх seeds раскрыть все результаты, не выбрать худший или лучший. Такая разность описывает этот контроль, а не точный permutation p-value. Положительный noise-only/shuffled результат требует проверки common-step структуры, выравнивания, fit provenance и причинности; самостоятельно он не доказывает leakage. Для regime controls границы определяются по fitting X. Подтверждённая утечка или нарушение scorer останавливают исследование; неоднозначный контроль остаётся задокументированным ограничением до завершённого аудита. Discovery включает все неудачные варианты, не только лучший. На confirmation только один кандидат плюс baseline, без noise/shuffle экспериментов и промежуточных peeks. Провал не разрешает новый поиск подтверждения ни на том же holdout, ни автоматически на свежем. H6/H7 — будущие отдельные предложения: до новой согласованной кампании и учёта множественных попыток их результаты exploratory. При успешном TRAIN-confirmation официальный validation оценивает тот же frozen кандидат и comparator, без дообучения на confirmation/tuning и без перенастройки. Отчёт публикуется даже при отсутствии официального прироста; после него исследование не возвращается к настройке с названием «закрытая валидация».

## Ресурсы

Свободный диск около 19 GiB; RAM/оборудование не измерены. `uv` не найден, `.venv` отсутствует: проектные команды пока не считаются исполнимыми. Окружение проекта подготавливается отдельно после design approval по правилам проекта; SciPy/sklearn/statsmodels не заявлены, в дизайне хватает NumPy/PyArrow и notebook Matplotlib из текущих зависимостей. Новые зависимости не добавляются.

Предлагаю ceiling 512 MiB живых исследовательских массивов, 256 MiB persisted outputs на run и 2 GiB всех anabol outputs; резерв минимум 5 GiB диска. Это ограничения метода, не подтверждение достаточности RAM. Читать один raw-батч (~9 MB X), обрабатывать chunks для Gram/state, сохранять только маленькие matrices/moments и ограниченные plot samples. Не сохранять raw copies, all-row X/state, full TRAIN OOF/prediction cache. Covariance 112×112 мала в памяти, но полный quadratic pass дорог; sampled covariance для разведки маркируется приблизительной.

Перед масштабированием измерить wall time, peak RSS, IO и объём pilot-output. При превышении ceiling остановить run, сохранить статус/малые moments; не расширять swap/cache автоматически. При неизвестном доступном RAM начать с минимального пилота и отказаться от больших буферов. Контрольный отчёт включает реально обработанные батчи/строки, а не запрошенный размер.

## Файлы и содержимое

Пути ниже относительно `participants/anabol`. Сейчас сохраняются только содержательные design/research/review notes и README/CHANGELOG по решению координатора; дерево реализации ниже **проектируемое**, не scaffold.

| Путь | Назначение и момент появления |
|---|---|
| `AGENTS.md` | Локальные правила, после согласования; `agentc.md` трактуется как опечатка, выбран discoverable AGENTS.md |
| `README.md`, `CHANGELOG.md` | Цель, статус, navigation/действительные prerequisites; история фактических изменений без вымышленных scores |
| `superpowers/specs/2026-10-12-research-workspace-design.md` | Этот дизайн и статус согласования |
| `research/2026-10-12-feature-engineering.md`, `research/sources.md`, `research/hypotheses.md`, `superpowers/reviews/2026-10-12-design-review.md` | Синтез, библиография с пределами чтения, ledger и critique; tracked текст |
| `agents/researcher.md`, `architect.md`, `analyst.md`, `reviewer.md` | Четыре задачи чтения/передачи; создать содержательно после approval, без agent framework |
| `scripts/research/dataset.py` | Только выбранные row groups → валидный raw SequenceBatch, manifest и воспроизводимый iterator |
| `scripts/research/statistics.py` | Streaming covariance/within-between, bounded rank sample, WP batch moments/bootstrap |
| `scripts/research/model.py` | Scaler, ridge и локальный model/predictor; без реестра классов; state/PCA добавить в этот модуль по мере подтверждения нужды |
| `scripts/research/run.py` | Один вход для manifest/config, stage и bounded outputs; research logic общая с notebook |
| `notebooks/01_baseline.ipynb` | Тонкая композиция E0/H1, карты/вывод, без второй реализации вычислений |
| `notebooks/configs/research.yaml` | Hydra defaults выбирает data/training/models; stage/sampling/outputs здесь |
| `notebooks/configs/data/connectome.yaml`, `training/research.yaml` | TRAIN path, masks policy; fit sample/seed и budget отдельно от estimator |
| `notebooks/configs/models/base.yaml`, `models/ridge/base.yaml`, `models/ridge/v1.yaml` | Общие model values → ridge family → только отличия версии; только реально используемая семья |
| `data/manifests/`, `data/outputs/<run>/figures/`, `data/artifacts/<run>/` | Generated manifest, moments/JSON/NPZ/resolved YAML, figures, числовой model artifact; локальный .gitignore исключает весь generated data |

Для обозримости — предлагаемая структура; код, роли, конфиги и generated-каталоги создаются только после approval и по мере необходимости:

```text
participants/anabol/
├── AGENTS.md                         # предлагается
├── README.md / CHANGELOG.md           # документальная стадия
├── research/
│   ├── 2026-10-12-feature-engineering.md
│   └── sources.md / hypotheses.md     # предлагаются
├── superpowers/
│   ├── specs/2026-10-12-research-workspace-design.md
│   └── reviews/2026-10-12-design-review.md
├── agents/                           # предлагается
│   └── researcher.md / architect.md / analyst.md / reviewer.md
├── scripts/research/                 # первый implementation slice
│   └── dataset.py / statistics.py / model.py / run.py
├── notebooks/                        # первый implementation slice
│   ├── 01_baseline.ipynb
│   └── configs/
│       ├── research.yaml
│       ├── data/connectome.yaml
│       ├── training/research.yaml
│       └── models/{base.yaml,ridge/{base.yaml,v1.yaml}}
└── data/                             # generated, ignored
    ├── manifests/
    ├── outputs/<run>/figures/
    └── artifacts/<run>/
```

Первый разрешённый implementation slice: E0/H1, один notebook, ridge, manifest/stats и необходимые конфиги. Новые notebooks, temporal/PCA files, residual/joint-модули появляются при соответствующем эксперименте. Не создавать пустые ensembles/kalman/cointegration/model families, универсальные registries и платформу оркестрации. Модули выше — максимум обязанностей первого slice; если логики мало, объединить dataset/run, сохранив читаемость.

Участник использует `compose_notebook_config`/`resolve_path` и Hydra/OmegaConf; `project_root` определяется один раз. Все пути от project_root, не cwd/YAML; `_self_` явно фиксирует override order, `hydra.job.chdir=false`, логи внутри anabol data. По необходимости `pkg://hft.configs` подключает общие defaults без копирования/модификации. Резолвленный конфиг сохраняется с run. Нельзя запускать общий train как загрузчик локального estimator. Каждый notebook заканчивается содержательным `## Вывод`, включая «эксперимент не выполнен», если так; заголовки ≤10 слов. Generated plots не коммитятся автоматически; отобранные малые итоговые таблицы вручную переносятся в tracked research notes с run provenance.

### Проект локальных инструкций

Полное обязательное содержание `AGENTS.md`: наследовать root AGENTS и Termins; разрешать запись только anabol; common data/core/чужие участники read-only; перед записью read-only Git baseline; не менять зависимости/не push; читать README и конкретную роль; distinguish факт/литература/гипотеза/результат; train-only fit и grouped split; validation закрыт; raw112/order/reset/warmup; no true labels at inference; only bounded outputs under ignored data; новые dirs по необходимости; notebooks final conclusion/короткие headings; handoff и статус в research notes; роль не расширяет авторизацию; после design approval writing-plans. Локальные инструкции не ослабляют root SAFE/QUALITY. Файл автоматически применяется как AGENTS.md по иерархии папок; инструкции роли читаются явно. Никакой daemon/автоматический dispatch не нужен.

| Роль | Выборочное чтение по порядку | Ответственность и передача |
|---|---|---|
| researcher | root AGENTS/Termins → local AGENTS/README → sources/hypotheses → data overview/METRIC и конкретные контракты | Проверить первичные источники, применимость к анонимным данным, prior/result distinction; передать research memo, ссылки/доступность, ranked hypotheses и открытые ограничения; без анализа/правок ядра |
| architect | root/local rules → researcher handoff → model_workflows → datasets/base/GRU/configuration/evaluator → relevant participant config | Выбрать минимальные границы, protocol/artifact/config и scientific gates; передать design с решениями/альтернативами, proposed defaults, approvals и будущими checks; не scaffold до approval |
| analyst | rules → approved design/plan → ledger → manifest/resolved config → dataset/statistics/model и METRIC | Выполнить только разрешённый stage; проверить fit provenance/causality и ресурсы; передать report/moments/run IDs, обе WP/CI, null controls, ограничения и решение; confirmation не открывать заранее |
| reviewer | rules → frozen task/design → handoff/actual diff → connected contracts → compact reports/sufficient stats | Свежий строгий аудит leakage, математической корректности, claims, масок, совместимости и scope; передать severity/evidence/path, blocking questions, pass/fail нужного gate; критика не разрешает новый scope |

Координатор вызывает роли в указанном пользователем порядке; исследовательский memo не является командой запуска анализа. Handoff — небольшой Markdown record: task/hypothesis IDs; author/role; status; inputs (пути+revision/run); scope/authorization; facts/proposals/results; outputs; split/fit provenance; tests actually run или “не выполнялись”; decisions; unresolved blockers; next role/action. Статусы: proposed → reviewed → approved → running → completed/inconclusive/rejected; blocked с конкретной причиной. Approval содержит ссылку на решение пользователя, не ставится агентом по молчанию. Hypothesis ledger хранит также abandoned варианты и число trials; bibliography — первичный источник, тезис, проверенная применимость и объём реально прочитанного. README содержит текущий статус «design only» до реализации; CHANGELOG записывает создание документов, не “добавлена работающая модель”.

## Будущие проверки дизайна

После согласования и реализации обязательны: prefix/suffix causality parity; online/offline и chunk parity; reset, повторяемость и 99 warmup update; disjoint manifest/duplicate-ID/schema/order; fit leakage scaler/PCA/top-k; covariance pooled=within+between и merge vs direct на малом массиве; GlobalAccumulator vs direct clip/weighted formula/zero variance; paired bootstrap moments с multiplicities; PCA load/save/subspace и predictor state independence; finite outputs/ошибки входа; config composition от разных cwd; bounded memory/no overwrite. Это перечень будущих проверок, **они сейчас не запускались**. Export/submission parity не утверждается.

## Основания и открытые решения

Контракты проверены чтением root AGENTS.md/Termins.md, docs/model_workflows.md, datasets/base/gru/configuration/evaluator/utils, pyproject/.gitignore и примеров nikita только для чтения. [Исследовательский memo](../../research/2026-10-12-feature-engineering.md) содержит научные источники и ограничения доступа: [PCA](https://pmc.ncbi.nlm.nih.gov/articles/PMC4792409/), [grouped validation](https://nsojournals.onlinelibrary.wiley.com/doi/10.1111/ecog.02881), [selection bias](https://www.jmlr.org/papers/v11/cawley10a.html), [model reliance](https://www.jmlr.org/papers/v20/18-760.html), [multitask learning](https://link.springer.com/article/10.1023/A:1007379606734), [factor residual stat-arb](https://math.nyu.edu/~avellane/AvellanedaLeeStatArb20090616.pdf). Они объясняют методы, не измеряют Connectome-прирост.

Для утверждения дизайна достаточно проверить предложенные решения: ridge-first, sealed TRAIN protocol, raw112/local internal state, ограниченный поиск и размеры ресурсов. Измерение RAM/времени pilot и подготовка uv — prerequisites реализации, а не основание выдумывать аппаратные характеристики. Допустимая потеря каждой WP при полезном сжатии не задана: до отдельного решения применяется критерий улучшения, паритет остаётся неопределённым. Других критических продуктовых вопросов для письменного дизайна не осталось.

Пропущены анализ данных, обучение, создание исполнимого каркаса и проверки реализации до согласования дизайна. Риск: гипотезы могут не дать прироста; скрытая семантика, режимный сдвиг и конечная TRAIN-выборка ограничивают интерпретацию и перенос на тест.
