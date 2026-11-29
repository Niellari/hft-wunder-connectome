# DeepLOB v5 weighted MSE: эпохи 5 и 6

Продолжение checkpoint четвёртой эпохи из deeplob-v5-weighted-mse-full-e4-cuda-20261106/checkpoints/batch-0000042428. Восстанавливаются текущие веса, AdamW, RNG и прежние лучшие веса. epochs=6 — суммарное число эпох: выполняются только две дополнительные, пятая и шестая. Optimizer step перед продолжением: 104912. База сравнения: epoch 4 WP=0.6692619314542758.

Источник source_snapshot идентичен предыдущему запуску. LR=0.0003, chunk_length=256, batch_size=32, seed=42, weighted MSE, CUDA FP32/TF32 off и остальные настройки сохранены. После каждой эпохи — полная official validation на 1873 батчах GPU.

Checkpoint эпохи 5: checkpoints/batch-0000053035/; эпохи 6: checkpoints/batch-0000063642/. Текущие и лучшие веса сохраняются вместе с AdamW/RNG и историей. Старые checkpoint остаются в прежних папках. Итоговые artifact/ и submission.zip относятся к лучшему validation WP среди эпох 1–6, а не обязательно к шестой; при равенстве сохраняется прежняя лучшая эпоха.

После завершения epoch-scores.json содержит таблицу всех эпох, epochN-validation.json — отчёты каждой, validation.json — отчёт выбранной, results.json — selected_epoch, history и latest_validation. До конца запуска результаты завершённых эпох доступны в metadata.yaml опубликованных checkpoint и train.log.

preflight.json подтверждает совместимость, восстановление AdamW/RNG и контрольные суммы исходного checkpoint. Логи mse= и history.training_mse означают обычный MSE; оптимизируется weighted MSE. Для продолжения экспериментальных checkpoint использовать source_snapshot. Общие исходники проекта и предыдущие результаты не изменяются этим запуском.
