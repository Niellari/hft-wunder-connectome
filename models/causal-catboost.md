# Причинный CatBoost baseline

Две независимые регрессии CatBoost предсказывают `t0` и `t1` по доступным на текущем шаге признакам. Это основной табличный ориентир для локального dev протокола, а не официальный результат соревнования. Реализация: [`src/hft/training/catboost_micro.py`](../src/hft/training/catboost_micro.py). Проверенные варианты перечислены в [`experiments/runs.jsonl`](../experiments/runs.jsonl).
