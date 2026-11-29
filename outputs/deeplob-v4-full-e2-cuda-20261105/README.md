# DeepLOB v4: продолжение второй эпохи на CUDA

Продолжение checkpoint первой эпохи из
`../deeplob-v4-full-e1-cuda-20261105/checkpoints/batch-0000010607`.
Восстанавливаются последние веса, AdamW и RNG; epochs=2 означает две эпохи
суммарно. Запуск выполняет только вторую эпоху.

Данные: 10607 train-батчей, 1873 validation-батча. Группа 32, чанк 256,
LR 0.0003, seed 42, FP32, TF32 выключен. Runtime и CUDA-окружение прежние.
Код включает векторизацию производных признаков и валидацию на GPU.
Исходный код и конфиг фиксируются в manifest.json и source.patch.

train.log — прогресс; process.json — PID; status.json — этап запуска.
epoch2-validation.json — оценка второй эпохи на полной validation-выборке.
validation.json — оценка выбранной лучшей эпохи; results.json содержит обе
эпохи и selected_epoch. artifact/ и submission.zip используют лучшие веса.
checkpoints/batch-0000021214/ хранит последние веса и AdamW для продолжения.
Первая эпоха и её артефакты сохраняются в прежнем каталоге.
