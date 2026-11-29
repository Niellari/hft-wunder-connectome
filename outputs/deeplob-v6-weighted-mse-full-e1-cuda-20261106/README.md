# DeepLOB v6: weighted MSE, одна полная эпоха

Свежий fit с seed=42 на всех 10607 train-батчах; затем полная validation на 1873 батчах CUDA, сохранение checkpoint с AdamW/RNG и сборка submission.zip. V6 использует backbone v5 с 94 причинными признаками и дополнительную MLP 112→32→2 от входа LSTM к прогнозу. Последний слой поправки начинает с нулей и обучается совместно с остальной сетью.

Параметры совпадают с запуском deeplob-v5-weighted-mse-full-e1-cuda-20261106: epochs=1, chunk_length=256, batch_size=32, LR=0.0003, weight_decay=0, gradient_clip=1, CUDA FP32, TF32 off, seed=42. Полные настройки в launch-config.yaml и config.yaml. Исходники v5 изолированы в source_snapshot; обновлены deeplob.py и конфиги архитектуры v6. Изменение сети относительно v5 зафиксировано в architecture-vs-v5.patch.

Weighted MSE: w=abs(clamp(y,-2,2)); среднее по таргетам sum(w*(p-y)^2)/max(sum(w),1e-8). Prediction и residual не обрезаются. Логи mse= и history.training_mse показывают обычный MSE. Loss записан в metadata.training configuration. Это экспериментальная копия общего цикла с исправленным преобразованием OmegaConf loss в plain dict; для продолжения checkpoint использовать source_snapshot.

Короткие проверки: check_serialization.py, check_loss.py, smoke.py. preflight.json подтверждает GPU fit, validation, загрузку checkpoint с optimizer/RNG и изолированную проверку ONNX ZIP с реально ненулевой fast_head. Артефакты smoke/ относятся только к проверке, а не полному обучению.

Предыдущие веса v5 и общий рабочий код этим запуском не меняются. Результат полного запуска: results.json, validation.json, artifact/, checkpoints/batch-0000010607/, submission.zip; статус — status.json, лог — train.log.
