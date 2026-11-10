# M4: сравнение нелинейных residual-голов

Статус: пакет одобрен пользователем 2026-11-09; пятая попытка завершила 200/200 fits. Предыдущие четыре попытки были incomplete; в четвёртой найден broadcast `(n,n,2)`, исправленный rowwise. Итоговые метрики и ограничения — в [M4 results report](../../research/2026-11-10-M4-nonlinear-heads-results.md). Эксперимент остаётся условным posthoc-сравнением на frozen cache, не held-out оценкой.

## Вопрос

Может ли один из пяти заранее заданных рецептов residual-головы изменить метрику frozen submission на уже сохранённых прогнозах: spline-GA²M, CatBoost, MLP, soft MoE или RBF через Nyström? Цель — сравнить ограниченные рецепты в одинаковом контуре, а не найти лучший набор гиперпараметров.

## Данные и границы вывода

- Замороженный H15 cache: `data/outputs/H15_q10_validation_predictions/validation_predictions.parquet`; 1 873 последовательности, 3 528 273 scored-строки, включая 187 строк на `step_in_seq=99`; 3 528 086 scored-строк имеют `step_in_seq>=100`.
- Текущая база — submission `submission_gru_lag_balanced_2500_100t` (GRU, калибровка и лаговый XGBoost). Модель и кэш идентифицируются существующими SHA256 из H15/M3.
- Командный инвентарь прямо фиксирует, что train split champion не восстановлен. Повторная проверка VALID и неизвестная ancestry базовых прогнозов запрещают трактовать результат как held-out качество, независимую валидацию или прогнозируемый выигрыш. Результат описывает только условную posthoc-коррекцию данного frozen cache.
- Используется сохранённый M3 nested manifest: 5 outer × 3 inner разбиений целых `seq_ix`. Это разбиение групп для обучения головы, не time-forward split. Связи source/session/time между `seq_ix` неизвестны.
- Не переобучать GRU или XGBoost, не выбирать семью по outer scores, не добавлять rolling-risk, H13-кластеры, новые рыночные признаки или position/time feature.

## Общий контракт

Каждая target-specific голова получает одинаковый набор: два clipped-прогноза базы `p0,p1` и 14 M3 prefix-100 статистик: четыре `R/V`, восемь channelwise `IQR(dv)` и два `q95` нормы приращений. Prefix-признаки вычисляются только по строкам 0–99; они постоянны внутри последовательности. Повторно используются M3 transforms: `dv` RMS scales fit-only; `V`, `IQR(dv)` и `q95` проходят `log1p`; затем непрерывные признаки стандартизуются отдельно внутри каждого train fold. Невалидные статистики заменяются train-медианой и сопровождаются бинарным missing-indicator; 14 missing flags сохраняются и тогда, когда все равны нулю. Итого общий input фиксирован на 30 колонках. `seq_ix`, targets и scoring mask не входят в feature vector. Prefix feature code читает только исходные X-строки 0–99. На каждой suffix-строке голова получает её текущие frozen base outputs `p0,p1` плюс неизменные 14 prefix-статистик; raw market features этой suffix-строки в голове не используются.

Для target `t`:

- `y_t = clip(target_t, -2, 2)`, `p_t = clip(base_prediction_t, -2, 2)`;
- модель оценивает residual `r_t = y_t - p_t`;
- scorer weight `w_t = abs(y_t)`;
- финальный выход: `clip(p_t + alpha * delta_t, -2, 2)`;
- для всех семей общий `alpha ∈ {0, 0.1, 0.25, 0.5, 1}`. Для каждого alpha считаются три inner-fold global WP, затем alpha выбирается по простому среднему этих трёх значений; tie выбирает меньший alpha. Outer-test scores при выборе не используются. `alpha=0` — identity.

При каждом fit из scored suffix каждой train-последовательности детерминированно и равномерно без возвращения выбираются `k_b=min(256,n_b)` строк, где `n_b` — число eligible rows этой последовательности. Те же row IDs используются всеми семьями и обоими targets. Seed sample равен `20261109 + 1000*outer_fold + context_code`, где `context_code=0,1,2` для inner-folds и `99` для outer refit. Вероятность включения строки `pi_i=k_b/n_b`; обучающий вес `a_i=w_i/pi_i`. Seed модели детерминированно получается из `20261109 + 10000*outer_fold + 100*context_code + 10*family_id + target_id`; порядок `family_id`: GA²M=0, CatBoost=1, MLP=2, MoE=3, RBF=4; `target_id`: t0=0, t1=1. Seed не подбирается. Native weighted learners получают `a_i`. MLP приближает weighted objective resampling-with-replacement с `q_i ∝ a_i` и числом draws, равным числу общих train sample rows; фиксируются seed, draw count, число уникальных строк и ESS. Это конечновыборочная аппроксимация с дополнительной дисперсией.

Основная метрика — официальный global weighted Pearson, агрегированный по всем held-out scored строкам с `step_in_seq>=100`, отдельно для обоих targets и их среднего. Вторичная метрика повторяет официальный полный score; строка 99 у каждой модели остаётся frozen base. Локальные Pearson по батчам не усредняются вместо global scorer. Сравнения парные на одинаковых строках. Изменчивость показывается по пяти outer folds; никакого формального независимого подтверждения или выбора победителя по ним нет.

## Кандидатные рецепты

Все модели fit отдельно для каждого target, используют общий набор признаков и loss, кроме отмеченной аппроксимации MLP. Непрерывные 16 признаков (`p0,p1` и 14 prefix stats) стандартизуются train-only; missing flags остаются 0/1. Общий input всегда имеет 30 колонок; missing flags могут все быть нулевыми.

| Семейство | Заранее заданная форма и параметры |
|---|---|
| Spline-GA²M | `SplineTransformer(knots="quantile", n_knots=4, degree=3, extrapolation="linear", include_bias=False)` для 16 continuous-признаков; flags входят линейно. Добавить четыре bilinear interactions: стандартизованный `p_target × R_i0`, `p_target × V_i0`, `p_target × R_i1`, `p_target × V_i1`. `Ridge(alpha=10, fit_intercept=True, sample_weight=a_i)`. Произведения строятся из стандартизованных величин. |
| CatBoost | `CatBoostRegressor(loss_function="RMSE", iterations=256, depth=3, learning_rate=0.03, l2_leaf_reg=10, thread_count=1)`, `sample_weight=a_i`, фиксированный seed по указанной формуле. Остановка только по фиксированному числу итераций. |
| MLP | `MLPRegressor(hidden_layer_sizes=(16,), activation="relu", solver="adam", alpha=1e-4, batch_size=8192, max_iter=60, early_stopping=False)`. Fit на MLP weighted-resample, seed фиксирован. Записать convergence warning и итоговую loss; seed не подбирать. |
| Soft MoE | Три softmax-эксперта: два affine residual experts по стандартизованным `[p0,p1,1]` и один фиксированный zero-residual expert. Линейный gate получает общий 30-column input; третий logit зафиксирован как reference. Оптимизация `scipy.optimize.minimize(method="L-BFGS-B")`, не более 100 итераций, `ftol=1e-6`, `gtol=1e-5`, детерминированная малошумная инициализация. Для `a_i=w_i/pi_i` loss нормирован: `sum(a_i*(delta_i-r_i)^2)/sum(a_i) + (lambda_E/2)*sum(||expert coefficients and intercepts||²) + (lambda_G/2)*sum(||gate slopes||²)`, где `lambda_E=lambda_G=0.01`; gate intercepts и фиксированный zero expert не штрафуются. |
| RBF Nyström | Train-only standardized 30-column input, `Nystroem(kernel="rbf", n_components=128, gamma=1/30, random_state=seed)` и `Ridge(alpha=10, fit_intercept=True, sample_weight=a_i)`. Точная Kernel Ridge не используется. |

Настройки моделей фиксированы; вложенный подбор касается только общего `alpha`. Если библиотека/интерфейс не поддерживает указанный параметр или fit даёт неfinite результат, рецепт считается failed/incomplete — настройку после просмотра результатов не менять.

## Nested сравнение и ограничения

Для каждого outer fold M3 manifest задаёт held-out `seq_ix`; три inner folds используются для выбора `alpha` каждого кандидата по среднему трёх inner-fold WP. После выбора каждый рецепт refit-ится на всём outer-train sample и предсказывает все eligible outer-test строки. Сохранить OOF-прогнозы каждого рецепта. Сопоставить их с frozen base и M3 `selected` OOF только как контекстными линиями.

Положительный pooled `delta WP` на этом cache означает лишь улучшение retrospective conditional score для данного рецепта и split. `alpha=0` или неположительный результат означает отсутствие наблюдаемого выигрыша в этом дизайне. Разные знаки по folds/targets либо неустойчивая коррекция считаются неопределённым сигналом. Ни один исход не доказывает физический режим, независимый generalization или реальную инференсную пользу; для таких выводов нужны известная ancestry и новая нетронутая оценочная выборка.

## Ресурсный предел

Работать последовательно, одним CPU thread для CatBoost, без параллельных fits. Максимум одного full-coverage sample set — 479 488 строк (1873×256); в одном inner train fit около 255 тыс. строк, в одном outer refit около 383 тыс. Всего 5 семей × (15 inner + 5 outer) × 2 targets = 200 fits. MLP ограничен 60 epochs (около 0.69 млрд row presentations для всего пакета). Пакетная трансформация/evaluation — chunks не более 65 536 строк; peak RSS hard cap 4 GiB; общий wall-time cap 4 часа. Превышение любого cap завершает запуск со статусом `incomplete`; нельзя пропускать тяжёлую семью, менять конфиг или ранжировать неполный набор. Перед повтором обязателен внешний macOS footprint watchdog: sample interval около 2 секунд, abort при footprint не менее 4 GiB или если watchdog недоступен. Guard не меняет статистический рецепт; RSS 4 GiB и wall time 4 часа остаются действующими лимитами.

## Артефакты после утверждения запуска

- Runner: `scripts/research/m4_nonlinear_heads.py`.
- Config: `notebooks/configs/training/m4_nonlinear_heads.yaml`.
- Краткая запись эксперимента: `notebooks/experiments/M4_nonlinear_heads.ipynb`.
- Ignored outputs: `data/outputs/M4_nonlinear_heads/`.

Сохранять cache/manifest/code hashes, sampled row IDs, inclusion probabilities и веса, train-only transforms, параметры и seeds, внутренние alpha scores, все OOF forecasts, полные и suffix WP, per-fold deltas, warnings/runtime/RSS и статус завершения. Не запускать all-cache refit после nested сравнения.

## Предшествующие материалы

- [M3 design/results](2026-11-09-M3-experiment-budget-design.md)
- [M1 target heads](../../notebooks/experiments/M1_target_head_baselines.ipynb)
- [M2 cluster heads](../../notebooks/experiments/M2_joint_cluster_heads.ipynb)
- [Team inventory: champion provenance](../../cursor_develop/research/team-inventory.md)
- [sklearn `MLPRegressor`](https://scikit-learn.org/1.6/modules/generated/sklearn.neural_network.MLPRegressor.html), [sklearn `SplineTransformer`](https://scikit-learn.org/1.6/modules/generated/sklearn.preprocessing.SplineTransformer.html), [sklearn `Nystroem`](https://scikit-learn.org/1.6/modules/generated/sklearn.kernel_approximation.Nystroem.html), [CatBoost weighted fit](https://catboost.ai/docs/en/concepts/python-reference_catboostregressor_fit).
