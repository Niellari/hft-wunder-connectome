# DeepLOB v4: weighted MSE, одна эпоха

Свежий fit v4 на всех 10607 train-батчах, одна эпоха, затем полная validation на 1873 батчах GPU и экспорт submission.zip. Настройки — launch-config.yaml; исполняемый код — source_snapshot/hft.

Weighted MSE: w=abs(clamp(y,-2,2)), среднее по таргетам от sum(w*(p-y)^2)/max(sum(w),1e-8). Prediction и residual не обрезаются. Отчёты mse= и history.training_mse показывают обычный невзвешенный MSE, оптимизируется weighted MSE. Выбор loss записан в metadata.resolved_config.training.loss и training_state.training_config.loss.

Это отдельный экспериментальный прогон до интеграции loss в общее ядро. Инференс-артефакт совместим с архитектурой v4; для восстановления экспериментального training checkpoint использовать эту копию исходников. Исходный код проекта не изменён этим запуском. V6 не создаётся.
