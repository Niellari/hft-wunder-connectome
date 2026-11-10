# План M4: сравнение нелинейных голов

**Статус:** пользователь одобрил пакет 2026-11-09; пятая попытка завершилась 200/200 fits, предыдущие четыре были incomplete. Итоговый ноутбук и [подробный отчёт](../../research/2026-11-10-M4-nonlinear-heads-results.md) содержат метрики, проверки и ограничения.

## Задачи исполнения

1. Загрузить frozen H15 prediction cache и точный M3 nested manifest. Проверить и записать SHA256 входов, соответствие sequence IDs и отсутствие пересечения train/inner-validation/outer-test внутри каждого fold.
2. Для каждого fit взять детерминированные общие 256 scored suffix строк на sequence (или все, если доступно меньше); сохранить включённые IDs и `pi_i`. На train subset рассчитать weighted fit values `a_i=abs(clip(y,-2,2))/pi_i`.
3. Prefix feature code вычисляет 14 M3 статистик только по исходным X-строкам 0–99; `dv` масштабы, imputation и преобразования fit-ятся только на соответствующих train sequences и замораживаются для validation/test. Обучающий estimator получает sampled suffix-row inputs `[current p0,p1, prefix stats]`, residual targets и weights только для train IDs. Inner-validation и outer-test labels передаются только scorer; raw suffix market features не входят в prefix feature vector.
4. На одинаковых строках обучить пять фиксированных target-specific рецептов: spline-GA²M, CatBoost, MLP, soft MoE, Nyström-RBF. Проверить пять общих shrinkage `alpha` по трём inner-fold global WP для каждого рецепта; выбрать по простому среднему inner-fold scores, при равенстве — меньший alpha. Затем refit-нуть каждый рецепт на полном outer train sample и сохранить OOF forecasts.
5. Соблюдать вычислительный потолок: последовательный режим; максимум 200 fits; MLP 60 epochs; transform/evaluation chunks ≤65 536; RSS ≤4 GiB; wall time ≤4h. Превышение даёт `incomplete`, без частичного межсемейного сравнения. Перед повтором обязателен внешний macOS footprint watchdog с шагом около 2 s и пределом 4 GiB; при превышении или недоступности watchdog запуск abort-ится.
6. Сверить coverage, finite outputs, clipping, step boundaries, split membership, transforms, hashes и известную lineage cache→base artifact. Проверить непересечение групп внутри head CV; train ancestry champion GRU/XGBoost записать как unknown и не пытаться вывести её из manifest. Записать результаты и ограничения в M4 notebook и output summary.

## Метрики и представление

- Первично: pooled official global weighted Pearson по `step_in_seq>=100`; target-wise и их среднее.
- Вторично: полный официальный global score с неизменным frozen base output на step 99.
- Контрольные линии: frozen base и M3 `selected` OOF. Для каждого семейства вывести pooled delta, пять fold deltas, выбранный alpha, target-wise results, runtime и convergence.
- Показать график paired `delta WP` по outer folds и компактную таблицу моделей. Локальные batch Pearson не усреднять как общий score.

## Возможные результаты и решение

- `alpha=0` или нулевой/отрицательный pooled delta у большинства рецептов: на этом cache не виден conditional correction gain; не расширять поиск только ради победителя.
- Положительный delta у одного или нескольких рецептов, но разный знак по folds/targets: результат нестабилен; выбрать следующую проверку только после обсуждения с пользователем.
- Положительный pooled delta и одинаковое направление во всех folds: это приоритет для нового теста, но не победитель и не доказательство улучшения вне cache.
- Ошибка известных cache/split hashes, leakage внутри head CV, недостающие строки или превышение ресурсов: завершить `incomplete/invalid`; ancestry champion GRU/XGBoost остаётся `unknown`, не интерпретировать ranking как held-out generalization.

## Ограничение результата

Из-за неизвестного train split базовой submission и многократного использования VALID выводы остаются ретроспективными и условными на frozen prediction cache. Nested split здесь оценивает повторяемость head fit при разбиении `seq_ix`, но не качество базового предиктора на независимой или будущей выборке. Отдельная rolling trailing-100 оценка предсказательной силы не входит в M4.
