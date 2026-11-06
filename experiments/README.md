# Эксперименты

Каждый каталог отвечает на один вопрос. Внутри — только короткий `README.md` и, когда это часть контракта, малая схема. Исполняемый код находится в `src/hft`, все подтверждённые запуски — в едином [`runs.jsonl`](runs.jsonl). Веса, прогнозы и кэши остаются во внешнем хранилище.

| Эксперимент | Что проверяли |
| --- | --- |
| [`market-data-structure`](market-data-structure/README.md) | Форму батчей, warm-up и причинный порядок обработки. |
| [`causal-baselines`](causal-baselines/README.md) | Простые причинные CatBoost/MLP baseline. |
| [`feature-family-comparison`](feature-family-comparison/README.md) | F0–F4 и выбор причинного F2. |
| [`f2-component-ablation`](f2-component-ablation/README.md) | Вклад групп разностей и EMA в F2. |
| [`f2-core-selection-192`](f2-core-selection-192/README.md) | Сжатие F2-660 до замороженного ядра A-192. |
| [`feature-ab-36`](feature-ab-36/README.md) | 37 изолированных добавок к A-192 и совместный B-252. |
| [`boosting-weighted-objective`](boosting-weighted-objective/README.md) | Weighted objective и ёмкость XGBoost. |
| [`phase-behavior`](phase-behavior/README.md) | Поведение GRU и F2 в причинных фазах. |
| [`joint-inference`](joint-inference/README.md) | Качество и one-CPU стоимость ONNX + XGBoost. |
| [`micro4-pca-events`](micro4-pca-events/README.md) | Group PCA и причинные MICRO4-события. |
| [`data-regime-scaling`](data-regime-scaling/README.md) | Масштаб данных при фиксированном протоколе. |
| [`snapshot-event-features`](snapshot-event-features/README.md) | Snapshot- и event-признаки с controls. |
| [`temporal-history-features`](temporal-history-features/README.md) | Длинную историю, event-time, CUSUM, Haar и recurrence. |
| [`temporal-pattern-features`](temporal-pattern-features/README.md) | Entropy, signatures, kernels и motifs. |
| [`learned-representations`](learned-representations/README.md) | Learned encoders против PCA/random controls. |
| [`landscape-dynamics`](landscape-dynamics/README.md) | Динамические гипотезы Wave 6. |
| [`capacity-data-feature-scaling`](capacity-data-feature-scaling/README.md) | Совместное изменение ёмкости, данных и признаков. |
| [`compute-backend-preflight`](compute-backend-preflight/README.md) | Только технический CPU/GPU preflight. |

Global WP всегда публикуется вместе с протоколом. Результаты разных split нельзя объединять в общий рейтинг.
