# Базовая модель и матрица признаков

F2 оказался наиболее полезным среди ранних матриц на локальном dev split `feature-matrix-dev32-seed42`: CatBoost F2 достиг Global WP **0.312812**, F0 — **0.268277**. Декомпозиции F2 P (**0.294810**), PD (**0.269786**) и VT (**0.303173**) не превзошли исходный F2.

В большем режиме `f2-b-512x1024-dev32-seed42` F2-B — ориентир **0.364162**. Полные условия и метрики: [`feature-family-comparison`](../experiments/feature-family-comparison/), [`f2-component-ablation`](../experiments/f2-component-ablation/) и [`data-regime-scaling`](../experiments/data-regime-scaling/). Это серия отбора на одном dev наборе, не official validation.
