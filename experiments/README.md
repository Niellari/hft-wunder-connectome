# Эксперименты

Каждый каталог — воспроизводимый запуск или связанная серия. `runs.jsonl` — канонический реестр фактически полученных результатов; крупные веса и прогнозы остаются вне Git.

| Каталог | Вопрос |
| --- | --- |
| [`f2-core-selection-192`](f2-core-selection-192/README.md) | Проверяли, сколько из 660 F2-признаков действительно нужно многовыходному бустингу: зафиксированы 192 ordered columns, качество и ускорение полного инференса. |
| [`feature-ab-36`](feature-ab-36/README.md) | Результаты 36 семейств и 37 A/B-конфигураций на A-192, сравнение XGBoost/CatBoost и обоснование шести семейств для следующего общего теста. |
| [`market-data-structure`](market-data-structure/README.md) | Проверяли форму независимых последовательностей, warm-up и допустимость причинной обработки; это основа протокола, а не результат модели. |
| [`micro4-pca-events`](micro4-pca-events/README.md) | F2 дополняли train-only group PCA и причинными событиями; Events выиграли внутри отдельного MICRO 4 split, но не сопоставимы с прежними сериями. Historical directional change сохранён, но исключён из выводов из-за future leakage. |
| [`causal-baselines`](causal-baselines/README.md) | Сравнили текущие 112 значений с простыми причинными лагами и MLP; лаги не улучшили baseline. |
| [`feature-family-comparison`](feature-family-comparison/README.md) | Сравнили пять точных семейств: стандартизацию, разности/EMA, сводные группы и взаимодействия. Причинный F2 выиграл у CatBoost и MLP на одном dev. |
| [`f2-component-ablation`](f2-component-ablation/README.md) | К текущим 112 входам добавляли разности на лагах и EMA этих изменений для price-like, volume-like и trade-like групп. Полный F2 улучшил локальный F0, но вывод ограничен одним dev split. |
| [`data-regime-scaling`](data-regime-scaling/README.md) | Меняли число независимых train-последовательностей и строк на последовательность; 512×4 096 дало лучшую точку в этой серии. |
| [`snapshot-event-features`](snapshot-event-features/README.md) | Из текущих групп анонимизированных входов считали квантили, концентрацию, PCA-остатки, а из причинных разностей — события, их возраст и частоту. S02 и E04 activity control дали положительные dev-оценки, но controls и интервалы ограничивают вывод. |
| [`temporal-history-features`](temporal-history-features/README.md) | Проверяли дальнюю историю, event-время, CUSUM, Haar и recurrence; ни один вариант не дал устойчивого выигрыша над F2. |
| [`temporal-pattern-features`](temporal-pattern-features/README.md) | Проверяли entropy, path signatures, causal kernels и motifs с matched controls; положительные точки не подтвердились. |
| [`learned-representations`](learned-representations/README.md) | Проверяли learned encoders против PCA/random/static controls; лучшая точка PCA, но ни один вывод не независим. |
| [`landscape-dynamics`](landscape-dynamics/README.md) | Wave 6: восемь динамических hypotheses и controls; только G1 номинально положителен, Stage C не подтвердил комбинацию. |
| [`capacity-data-feature-scaling`](capacity-data-feature-scaling/README.md) | Матрица 24 запусков ёмкости/данных/признаков; максимум 0.386733, но historical параметры M0/M1 частично не опубликованы. |
| [`compute-backend-preflight`](compute-backend-preflight/README.md) | Технические CPU/GPU preflight, не научные оценки качества моделей. |
