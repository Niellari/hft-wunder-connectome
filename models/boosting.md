# XGBoost

`hft.models.boosting.XGBoostModel` поддерживает три причинных recipe:

- `a192-v1` — замороженное ядро 192 признаков;
- `b252-v1` — A-192 + RESID, LEAD, DETREND, BOCPD и две group PCA;
- `micro4-b-v1` — полный F2 + train-only PCA + причинные события.

Обучение поддерживает обычный MSE и `competition_weighted`. Последний клипует target в `[-2,2]` и использует `abs(target)` в градиенте. Конфиги: `src/hft/configs/models/boosting` и `src/hft/configs/training/boosting.yaml`.

Нативный XGBoost требует Python 3.12. Submission экспортируется в ONNX и не импортирует XGBoost в конкурсном runtime. Веса в репозитории не хранятся.
