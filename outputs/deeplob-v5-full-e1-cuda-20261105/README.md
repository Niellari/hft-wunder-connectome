# DeepLOB v5: одна полная эпоха на CUDA

Свежая модель v5 с 94 дополнительными причинными признаками, seed 42.
Обучение: 10607 уникальных батчей, 212140000 событий, одна эпоха.
Validation: все 1873 батча, 37460000 событий, устройство CUDA.
Группа 32, чанк 256, AdamW LR 0.0003, weight decay 0, gradient clip 1.
FP32, TF32 отключён; feature_compile=compile, обычный расчёт при validation
и экспорте. Runtime: PyTorch CPU threads 4, inter-op 1, Arrow CPU 4 / I/O 2.

Код и разрешённые настройки фиксируются в manifest.json, config.yaml
и source.patch, включая незакоммиченную поддержку feature_compile.
train.log содержит прогресс, process.json — PID, status.json — этап.
После завершения сохраняются artifact/, epoch checkpoint с AdamW/RNG,
validation.json, results.json и submission.zip с проверкой сборщика.
Первая эпоха v4 использует тот же полный train/valid split; её локальный WP
0.6376475611312584 и тестовый WP 0.61365 — отдельные результаты.
