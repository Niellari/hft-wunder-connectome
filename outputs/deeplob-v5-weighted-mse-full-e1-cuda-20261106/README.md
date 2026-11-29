# DeepLOB v5: одна эпоха с weighted MSE

Fresh fit с seed=42 на всех 10607 train-батчах, затем полная validation на 1873 батчах и сборка submission.zip. Оба этапа на CUDA. Это обучение с нуля, в отличие от прежнего короткого дообучения v5.

Параметры: launch-config.yaml. Код: source_snapshot/hft. Weighted MSE: среднее по таргетам sum(abs(clamp(y,-2,2))*(p-y)^2)/max(sum(abs(clamp(y,-2,2))),1e-8). Отчёты mse= и history.training_mse показывают обычный MSE, оптимизируется weighted MSE. Loss записан в метаданных обучения.

Нормализация training.loss в plain dict исправляет сериализацию checkpoint после Hydra. check_serialization.py воспроизводит прежнюю ошибку до исправления. check_loss.py проверяет обновления весов и MSE на CPU/CUDA. smoke.py проверяет обучение v5, validation, сохранение/загрузку artifact и checkpoint с optimizer/RNG, изолированную проверку ZIP (preflight.json).

Это экспериментальная копия до интеграции выбора loss в общий код. Для продолжения её training checkpoint использовать source_snapshot. Исходные файлы проекта и старые веса этим запуском не изменяются. Смоук-артефакты находятся в smoke/ и не являются результатом полного обучения.
