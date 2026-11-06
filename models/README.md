# Модели

В Git хранятся код, конфигурации и описания. Готовый экземпляр модели состоит из весов и одного файла метаданных; тяжёлые checkpoints и predictions публикуются отдельно.

| Семейство | Статус | Описание |
| --- | --- | --- |
| CatBoost F0–F4 | исследовательский baseline | [`causal-catboost.md`](causal-catboost.md) |
| GRU | реализована, готовых весов в Git нет | [`gru.md`](gru.md) |
| DeepLOB v1–v6 | реализована, есть causal history и fast head | [`deeplob.md`](deeplob.md) |
| XGBoost A-192/B-252/MICRO4 B | реализован, CPU/CUDA train и ONNX export | [`boosting.md`](boosting.md) |
| ONNX + boosting ensemble | проверен исследовательски, runtime слишком дорог | [`ensembles.md`](ensembles.md) |

Точные метрики находятся в [`experiments/runs.jsonl`](../experiments/runs.jsonl), а не в именах файлов модели.
