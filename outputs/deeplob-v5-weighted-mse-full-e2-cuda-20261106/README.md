# DeepLOB v5 weighted MSE: вторая эпоха

Продолжение checkpoint после первой полной эпохи из deeplob-v5-weighted-mse-full-e1-cuda-20261106/checkpoints/batch-0000010607. Восстанавливаются веса, AdamW и RNG; обучение начинается с эпохи 2 и optimizer step 26228. epochs=2 означает общее число эпох, поэтому этот запуск выполняет только одну дополнительную эпоху. LR=0.0003, chunk=256, группа=32, seed=42, loss=weighted_mse и все остальные настройки сохранены. Код source_snapshot идентичен первой эпохе.

preflight.json подтверждает совместимость данных/конфигов, восстановление AdamW/RNG и неизменность исходного checkpoint. База сравнения — полный validation WP первой эпохи 0.6572649475227277. Исторический лучший кандидат MSE→weighted MSE: 0.6617794019162966.

После обучения — полная validation на 1873 батчах GPU. epoch2-validation.json хранит результат именно второй эпохи; validation.json и artifact/ относятся к лучшей выбранной эпохе. Epoch-2 checkpoint с текущими весами и optimizer/RNG: checkpoints/batch-0000021214/. submission.zip собирается из лучших весов. В results.json отдельно указаны epoch2_validation и selected_epoch.

Отчёт training_mse и лог mse= сохраняют обычный MSE; оптимизируется weighted MSE. Общие файлы проекта и первая эпоха не изменяются. Настройки запуска — launch-config.yaml, статус — status.json, лог — train.log.
