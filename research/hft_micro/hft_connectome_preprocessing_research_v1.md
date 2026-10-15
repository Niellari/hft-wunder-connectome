# Alfa Connectome — каталог гипотез предобработки v1

Дата: 15 октября 2026. Статус: исследовательский реестр, **не** результаты Connectome. Подходы из внешних источников — переносимые идеи, а не гарантированные улучшения. Следующая редакция должна фиксировать результаты, а не переписывать первоначальные формулировки.

## 0. Контекст и границы применимости

В задаче 112 float32 входов: i0/i1, в каждом bid/ask 11 price-like + 11 volume-like, по 4 trade-price и 4 trade-volume, плюс a0..a7. Оба таргета описывают будущую динамику i0. `seq_ix` независимые последовательности по 20000 строк, шаги 0–98 разогрев; дальнейшие предсказания строго каузальны. Номер колонки — фиксированный идентификатор, но **не доказанный уровень глубины**. Доступен порядок по времени внутри последовательности, но не физические метки времени; поэтому 128 шагов != 128 миллисекунд. Ни настоящие заявки, ни отмены, ни сторона сделки не наблюдаются напрямую. Нельзя называть оценку по анонимным изменениям «истинным OFI» или вычислять настоящий microprice без проверки семантики.

На локальном фиксированном dev CatBoost F0 WP=0.268277, F2=0.312812. На однократной независимой проверке 64 train-role последовательностей F0=0.294907, F2=0.325270; F2-VT=0.319307. F2 включает причинные лаги/differences/EMA; F1/F3/F4 уже были изучены в первом цикле. Предшествующее STRUCTURE с фиксированным граф-агрегатом не улучшило линейную базу; **повторить простое графовое усреднение — не новая гипотеза**. Запрошено исследование иных представлений, а не дребезг вокруг лагов.

Запуск новых экспериментов не разрешён этим документом. Идеи ниже образуют гипотезы и их заранее сформулированные проверки, не результаты.

## 1. Семантические предварительные проверки (диагностика, не обучение)

**G01. Анонимная геометрия и соответствие уровней.** Для каждого инструмента × стороны изучить train-only: устойчивость рангов и попарных ценовых различий, совместные изменения цены/объёма, долю равенств, порядок по значению, частоту перестановки рангов, отрицательные/нулевые volume-like значения. Проверка: можем ли построить согласованный «псевдопорядок» и сопоставить price-like↔volume-like? Отдельно проверять согласованность между независимыми последовательностями. Ничего не выводить из номера индекса.

**G02. Семантика обновлений.** Измерить, как часто одновременно меняются 1, 2, ... 112 компонент, как коррелируют изменения p/v/dp/dv и являются ли строки snapshots или агрегированными событиями. Нельзя приравнивать разность объёма к отмене заявки, если price-like переиндексация/трансформация может менять представление.

**G03. Эффективная глубина памяти.** По нескольким train-only блокам измерить условную предсказательную добавленную информацию длинной истории с контролем ближней: плацебо-перемешивание старых отрезков, горизонты 32/128/512/2048 шагов, строго каузальные. Не путать длительность в шагах с реальным временем.

## 2. Гипотезы и реализации

### A. Структура снимка книги

**S01 — Order statistics вместо index-order** [высокий]. На каждой стороне price-like и volume-like независимо вычислить p10/p25/p50/p75/p90, trimmed range, асимметрию, долю значений выше train-квантиля, концентрацию; отдельно инвариантный вариант, в котором компоненты сортируются по наблюдаемому значению. Baseline: F2 + эти характеристики. Убедиться, что сортировка не смешивает пары price/volume. Проверяет форму распределения и полезность перестановочно-инвариантного представления. Источники: LOB shape / общая feature engineering из Optiver; перенос концепции.

**S02 — Liquidity concentration / gap-proxy** [высокий]. На documented bid/ask volume-like группах доля крупнейших k компонент от агрегата, Gini/HHI, entropy (только для неотрицательных физически осмысленных значений; иначе использовать robust ranks), число почти-нулевых колонок, максимальный зазор между порядковыми статистиками price-like; резкая асимметрия «пустоты» сторон. Не выдавать за реальный ценовой gap без восстановления уровней. Источник идей: Reddit gap imbalance; Optiver size pressure.

**S03 — Pair geometry / train-only matching** [высокий после G01]. В каждой стороне построить вероятное соответствие price-like–volume-like колонок по кообновлениям и стабильности связи, изучить Hungarian assignment, soft matching; оценить устойчивость по независимым seq_ix, а затем вычислять только надежные парные взаимодействия. Не использовать target для восстановления соответствий в первом проходе. Контроль: random matching, original features.

**S04 — Train-only latent book factors** [высокий]. PCA/SVD, robust PCA или sparse factor representation отдельно для i0/i1×(side,price/volume); передать коэффициенты проекции, reconstruction residual norm и долю вариации вне низкорангового подпространства. Вариант PCA по ΔX, а не по уровням. Принципиально отличает common-mode liquidity и idiosyncratic shock. Проекции обучаются только на train, без sequence IDs как признака.

**S05 — Dependency graph / spectral representation** [средний]. Обучить train-only граф между анонимными колонками по частным корреляциям изменений либо mutual-information на ограниченном наборе; features: графовые контрасты, spectral basis, Laplacian energy, локальная необычность изменения против соседей. Контроль: упрощённое прежнее graph mean, random graph, PCA. Источник: HLOB information-filtering networks. Не обещать, что HLOB-архитектура применима напрямую.

**S06 — Set encoder по сторонам** [средний, learnable representation]. Рассматривать 11 элементов каждой стороны как множество токенов с эмбеддингом фиксированного ID, price/volume — отдельные модальности при неподтверждённой связи. DeepSets / Set Transformer / cross-side attention -> небольшой 16–64-dimensional snapshot embedding; подавать как дополнительный input CatBoost/MLP. Выучить encoder только на train (например reconstruction next observed feature или supervised train-only), сравнивать по одинаковым split и train-only fitting. Контроль: PCA той же размерности, F2.

**S07 — Book asymmetry beyond sums** [средний]. Сравнивать robust quantile profiles обеих сторон; quantile-to-quantile offsets price-like, разницу концентрации, разницу хвостов распределений, side-specific shock stats. Если физические единицы price-like несовместимы, оставлять только обучаемые / ранговые контрасты. Физические mid, best bid, microprice, spread — только после строгой проверки G01, иначе не вычислять.

### B. Обновления, поток и восстановление

**E01 — Change-flow decomposition** [высокий]. Для каждой группы агрегировать count(Δx>ε), count(Δx<−ε), Σ max(Δx,0), Σ max(−Δx,0), sign imbalance, изменения по сторонам и динамику этих величин. Определить ε по train-only noise floor / tie distribution. **Proxy observed change flow, не true limit-order flow**. Сравнение: F2 и F2+E01.

**E02 — Event age / update burstiness** [высокий]. Счётчик шагов с последнего существенного изменения каждого агрегата, длина неизменной серии, time-since-last-bid/ask-shock, число событий за последние k шагов, Fano factor по блокам, доля одновременных обновлений. Проверка: какова роль частоты обновлений помимо амплитуды истории. Источники: point process / Hawkes / Reddit.

**E03 — Depletion / refill / resiliency** [высокий]. Для выбранных volume-like агрегатов детектировать существенное наблюдаемое падение и измерять текущую глубину восстановления, скорость возвращения к pre-shock baseline, знак и возраст события, повторные шоки. Только каузально, без будущего значения после текущего шага. Интерпретировать как proxy recovery, а не установленную refill order. Источник: Large (2007), resiliency literature.

**E04 — Absorption / disagreement between trade and book** [средний]. Детектор эпизодов, где trade-like активность растёт, а движение агрегированных price-like / side-shape не подтверждает её; signed mismatch, persistence, lagged response. При неизвестном знаке сделок — отдельно abs-активность и обе гипотезы знака, не придумывать aggressive buyer/seller. Источник: Reddit обсуждение absorption vs wall; считается идеей, не доказательством.

**E05 — Extreme event / surprise score** [высокий]. По train-only распределениям Δ volumes/prices прогнозировать нормальную амплитуду (robust scale или условная волатильность), возвращать standardized surprise, rank quantile, frequency of coincident extremes. F2 уже имеет дельты — новое здесь **не линейный лаг**, а относительная неожиданность шока и его синхронность.

**E06 — Self-/cross-excitation features** [средний]. Вместо полного Hawkes сначала causal decayed excitation state для наблюдаемых категорий event-types: bid-volume-drop -> subsequent price update, trade-like spike -> book-side-change; веса decay predeclared или обучить интенсивности без targets на train. Источник: Large (2007) multivariate Hawkes. Ограничение: известна последовательность шагов, но не физическая длительность интервала.

### C. Альтернативные представления времени

**T01 — Range of effective history** [высокий]. Обширно, но компактно: фиксированный F2 near-memory + добавить summary 128, 512, 2048 шагов, отдельно дать historical segment perturbation to distinguish noncausal leakage. Сравнение одного F2 baseline + 3 horizon variants. Главное — не просто повторить F2 и его ближайшие EMA.

**T02 — Event-time representation** [высокий]. Вместо каждых предыдущих N строк брать последние N **значимых** изменений выбранных price/volume aggregates, держать features от k последних обновлений и число шагов между ними. Контроль: обычные N-row histories той же размерности. Нет календарного timestamp — event-time означает обнаруженные feature changes.

**T03 — Regime / change-point state** [средний-высокий]. Online change-point score, volatility regime probability, run length after latest transition; например Page-Hinkley/CUSUM и 2-режимная причинная смесь по aggregated observable features. Не использовать будущий сегмент для нормализации или обнаружения точек. Источник: BOCPD / режимные TS.

**T04 — Path signatures / lead-lag signature** [высокий исследовательский риск]. Для 2–6 агрегированных каналов вычислять causal window depth-2 signature: ΣΔx, iterated integrals / ordered cross terms; отдельно lead-lag transform. Контроль: те же first-order aggregated returns + pairwise contemporaneous products. Проверяет важность **порядка двух типов событий**, а не сумму. Источники: LOB signature paper, Choi 2026.

**T05 — Multi-resolution wavelet/energy** [средний]. Causal Haar wavelet packet summaries на изменениях book-imbalance proxies / trade activity (8–512 шагов); высоко- и низкочастотные энергии, signed coefficients. Контроль: обычная EMA+rolling variance, same context. Для online реализации использовать только левую историю, не centered/offline wavelet!

**T06 — Nonlinear temporal feature libraries** [средний]. Выбрать 4–8 aggregated signals, вычислять rolling *causal* catch22 или ограниченные tsfresh элементы (entropy, outlier timing, approximate predictability, fluctuation analysis). Не исчислять 22×112×каждый ряд без sanity cost. Источники: catch22, tsfresh.

**T07 — Random temporal kernels (MiniRocket-style)** [средний-высокий]. Fixed random/dilated 1D conv over 8–16 selected derived channels, causal PPV/max/mean pooling в окне; затем CatBoost/MLP. Нельзя просто вызвать MiniRocket off-line, если та версия использует симметричный padding/полную серию. Проверка: causal streaming equivalence. Источник: MiniRocket, ROCKET.

**T08 — Motifs / shapelets** [средний]. Из train выбрать representative motifs bid/ask change bursts и relative order, по текущему окну считать минимальную дистанцию до 16–64 motifs и их recency. Сравнить с nearest-neighbor against random motifs, other TS controls. Источники: Shapelet literature, TS2Vec для learned alternative.

**T09 — Recurrence & ordinal patterns** [низкий-по-сложности / необычный]. Частота повторного посещения ближайших состояний истории, recurrence density в causal projection, entropy пермутационных шаблонов изменений (up-down-flat и т. п.). Различает oscillatory vs monotonic vs nonstationary regime. Источник: pyts recurrence / complexity literature. Полные O(W²) recurrence plots на каждом шаге не строить.

### D. Межинструментальные и условные состояния

**X01 — Causal lead-lag of i1↔i0 observed changes** [высокий]. Кросс-корреляционные состояния, weighted one-sided convolution, relative delay between changes, induced lag of i1 shock before i0 response; time-ordered cross products r_i1(t−k)*r_i0(t) for lags grouped 1..64; do not use future. Контроль: shuffled i1 history within train sequence preserving i0, and F2.

**X02 — Conditional regime interactions** [средний]. Rate of update bursts × volume concentration; shock surprises × aggregate liquidity; cross-instrument disagreement × local uncertainty. Проверять компактный набор 10–30 interactions с заранее определённой научной гипотезой, а не тысячи произвольных произведений.

**X03 — State similarity / train-only prototypes** [средний]. Learn 32–128 prototypes of current causal temporal embeddings using train only; distances / kernel weights to nearest prototypes, local regime id, distance from typical patterns. Не применять KNN, который для validation/test использует future states или метки из соседних held-out рядов. Источник: Optiver realized volatility winning nearest-neighbor feature engineering, **идея адаптирована** без исходной cross-asset структуры.

**X04 — Within-sequence adaptive normalization** [средний]. Вместо глобальной стандартизации создать causal dynamic normalization relative recent state: rolling robust median/IQR, standardization by recent volume/volatility/noise; сохранить исходные признаки и F2. Проверяет не обычный F1 (он уже отрицательный), а адаптацию к режиму. Train-only fixed hyperparams, no future window.

### E. Learnable/pretrained representations as part of preprocessing

**L01 — Train-only denoising/next-feature encoder** [средний]. 112 raw + 4 side tokens -> shallow autoencoder/1D conv trained to reconstruct masked current feature / forecast *next observable feature*, not target; then frozen latent z into CatBoost; use train-only sequences. Контроль PCA equal size. Next-feature use strict historical inputs, don't leak target.

**L02 — Contrastive short-history embeddings** [экспериментальный]. TS2Vec-like training on train-role only with causal augmentations; extract embeddings over the **past-only** window, not pooled bidirectional full future. Then model t0,t1 with CatBoost. Source: TS2Vec; offline augment context mixing would invalidate callback semantics.

**L03 — Stochastic projection / compressed temporal dictionary** [экспериментальный]. Random projection of 660-dimensional F2 then causal convolution pooled short+long context, train CatBoost. Contrast direct F2 and PCA-based compressed channels; helps see if redundancy limits efficient learning, not intended default.

## 3. Источники и статус

S = источник непосредственно описывает метод, A = перенос/адаптация (не заявлен успех на Connectome), C = сообщество / слабая проверка, H = собственная формулировка гипотезы.

1. Контекст dataset: private `docs/data_overview.md` at `NIKITA420240/wunder-connectome`, branch `bogdanchik`, fetched 2026-10-15. Стороны известны; порядок глубины неизвестен.
2. Cont, Kukanov, Stoikov (2010), Order book event impact (S): https://arxiv.org/abs/1011.6402
3. Xu, Gould, Howison (2019), Multi-level OFI (S): https://arxiv.org/abs/1907.06230
4. Large (2007), resiliency and Hawkes events (S): https://www.sciencedirect.com/science/article/pii/S1386418106000528
5. HLOB information-filtering dependency graphs (S): https://arxiv.org/abs/2405.18938
6. Kaggle Optiver Closing 1st place (S, other problem): https://www.kaggle.com/competitions/optiver-trading-at-the-close/writeups/hyd-1st-place-solution
7. Kaggle Optiver Closing community 50th solution (S): https://www.kaggle.com/competitions/optiver-trading-at-the-close/discussion/486666
8. Kaggle Optiver RV winner nearest neighbors (S): https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/discussion/274970
9. Reddit gap imbalance discussion (C, unverified profitability): https://www.reddit.com/r/algotrading/comments/1srjo8s/gaps_do_predict_the_price/
10. Reddit LOB recovery and cancellations discussion (C): https://www.reddit.com/r/algotrading/comments/1mzc440/who_else_is_using_the_order_book_in_their_algos/
11. Reddit time horizons & snapshots discussion (C): https://www.reddit.com/r/algotrading/comments/1u78e18/what_orderbook_features_are_useful_at_non_ultra/
12. Signature transforms for LOB (S): https://ieeexplore.ieee.org/document/10175387/
13. Lead-lag efficient signatures (S): https://onlinelibrary.wiley.com/doi/10.1002/for.70176
14. ROCKET and MiniRocket (S, nonfinancial TS classification): https://arxiv.org/abs/2012.08791
15. Catch22 temporal features (S): https://github.com/DynamicsAndNeuralSystems/catch22
16. TS2Vec hierarchical contrastive time-series features (S): https://ojs.aaai.org/index.php/AAAI/article/view/20881
17. Shapelets classification methods (S): https://link.springer.com/article/10.1007/s10618-010-0179-5
18. pyts recurrence transform (S): https://pyts.readthedocs.io/en/stable/modules/image.html
19. Event-time vs clock time in order books (S): https://www.sciencedirect.com/science/article/pii/S0165188915001797 (resiliency temporal), https://www.tandfonline.com/doi/full/10.1080/07474930701873341
20. HLOB official: https://www.sciencedirect.com/science/article/pii/S0957417424029452

Sources validate the existence/logic of an approach in **other** datasets. Their accuracy figures, trading P&L, and author interpretations have not been reproduced. Reddit ideas are seeds, not evidence. Grouped candidate S01, S02, ... have no Connectome performance estimates.

## 4. Proposed implementation waves (NOT authorization to run)

### Stage 0: feasibility & leakage gates
- Examine semantics G01/G02/G03 without fitting predictor: volumes positive? bid/ask scales comparable? within-side ordering recoverable? change frequency? effective memory? quantization/ties? correlation stability across seq_ix?
- Define eligibility of operations (true spread/OFI/microprice only if semantics sufficiently supported; otherwise proxy with appropriate naming). No invented physics.

### Wave I: 9 representations with most scientific novelty per fit
1. S01+S02 snapshot shape/concentration
2. S04 PCA group subspace & surprise
3. E01 change-flow sign/intensity
4. E02+E03 burstiness+resiliency
5. T02 event-time history
6. T04 path signatures (on a small set of representative channels)
7. T07 causal temporal random kernels
8. X01 i1→i0 lead-lag
9. T03/X04 regimes/adaptive normalization
Every option: `F2 + new family` compared to same F2, with exact aligned predictions, fixed data/fit policy. Include one destructive diagnostic `F2 without raw` only if separately authorized. Select candidates by likely decision impact and family-specific adaptivity, not expected ROI or authority.

### Wave II: conditional, higher-risk
10. S03 train-only matching if G01 says plausible
11. S05 spectral graph only if reliable edges; prior fixed graph averaging negative
12. S06 learnable Set Encoder
13. E04 absorption/mismatch
14. T05 causal wavelets
15. T06 catch22/tsfresh causal subset
16. T08 shapelets
17. T09 ordinal / recurrence
18. X02 conditional nonlinear interactions
19. X03 train-only prototypes
20. L01/L02 SSL representations

### Evaluation discipline
- Train/test split reproducible, train-only preprocessing, full online replay without future rows, reset by sequence.
- Use same consolidated sample size **after scaling experiment**, not 128 by habit. Keep comparability on same train manifest and same dev, feature family IDs and stored rescore.
- One strong tabular evaluator for the bulk; a fixed adequate sequential evaluator on a predeclared small *diverse* shortlist, not all features tested on every network.
- Separate exploratory dev ranking from independent untouched confirmation. When running >20 related comparisons, apply caution to dev winner's optimism. Prefer paired cluster bootstrap of Global WP by `seq_ix`, plus substantial gains and stability across sample sizes. Do not treat each row as independent.
- Logged surprises: an unchanged result may mean feature redundancy, bad semantics or weak architecture, not a universal refutation of the information class.
- Long/expensive candidates are optional in exploratory mode but may require distillation later for CPU 60min, 20MB size. Do not discard without representation experiment.

## 5. Claims not supported yet
- Cannot derive true market timestamps, real order additions/cancellations, confirmed spread/microprice, or physical LOB depth from anonymous fields.
- Cannot infer exact predictive price horizon or benchmark comparisons from local 32/64 dev sequences.
- Does not prove any proposed feature will help Connectome; all prioritize information gain and plausible upside, not guaranteed scores.
- No finite research can be literally exhaustive: maintain this **versioned living registry** and record new discoveries and failure modes. Avoid rewriting negative results.
