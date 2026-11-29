# DeepLOB v5 weighted MSE: эпохи 3 и 4

Продолжение checkpoint после второй эпохи: deeplob-v5-weighted-mse-full-e2-cuda-20261106/checkpoints/batch-0000021214. Восстанавливаются текущие веса, AdamW/RNG и прежние лучшие веса. epochs=4 — суммарное число эпох: выполняются только две дополнительные, третья и четвёртая. Исходники source_snapshot идентичны второй эпохе; LR=0.0003, chunk=256, группа=32, seed=42, weighted MSE и прочие настройки сохранены.

После каждой эпохи выполняется полная official validation на 1873 батчах GPU. Checkpoint третьей эпохи: checkpoints/batch-0000031821/; четвёртой: checkpoints/batch-0000042428/. Каждый хранит текущие и лучшие веса, состояние AdamW/RNG и историю с метриками. Исходные checkpoint первой и второй эпох остаются в прежних каталогах.

Итоговый artifact/ и submission.zip относятся к лучшей эпохе по validation WP среди 1–4, а не обязательно четвёртой. База перед продолжением — эпоха 2, WP 0.663920990037799. При равных score сохраняется прежняя лучшая эпоха.

По завершении epoch-scores.json покажет таблицу эпох 1–4; epochN-validation.json — отчёт каждой эпохи; validation.json — отчёт выбранной; results.json содержит selected_epoch, history, latest_validation и пути результатов. Пока идёт обучение, результаты завершённых эпох доступны в metadata.yaml опубликованных checkpoint и train.log.

preflight.json подтверждает восстановление optimizer step 52456 и совместимость данных/настроек. В логах mse= — обычный MSE, оптимизируется weighted MSE. Для продолжения этих экспериментальных checkpoint использовать source_snapshot. Лог — train.log; статус — status.json. Общие исходники проекта и предыдущие результаты этим запуском не меняются.
