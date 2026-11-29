# DeepLOB v4: полный train, одна эпоха на CUDA

Запуск 2026-11-05, ветка AK_research. Процесс запущен отдельно от чата;
PID и время запуска находятся в process.json, актуальная фаза — в status.json.

Параметры: вся train-выборка (10 607 батчей, 212,14 млн событий), одна эпоха,
группа 32, чанк 256, AdamW LR 0.0003, weight decay 0, gradient clip 1, seed 42.
GPU RTX 3050 Laptop, float32, AMP и TF32 отключены. PyTorch и Arrow настроены
на 4 CPU-потока; inter-op — 1, Arrow I/O — 2.

train.log показывает loss, обучающий WP и прогресс каждые 32 батча.
После эпохи выполняется полная CPU-валидация на 1 873 батчах (37,46 млн событий).
Промежуточные проверки отключены. Финальный checkpoint сохраняет AdamW/RNG.

- launch-config.yaml — параметры запуска и runtime.
- config.yaml — полностью разрешённая конфигурация общего workflow.
- manifest.json и source.patch — версии, контрольные суммы кода и применённый diff.
- checkpoints/batch-0000010607/ — полный checkpoint для следующей эпохи.
- artifact/ — лучшие веса для предсказаний.
- validation.json, results.json — итоговые метрики и время workflow.
- submission.zip — CPU submission после штатной изолированной проверки.

Продолжение следующей эпохи использует финальный checkpoint, те же данные и
training-параметры, epochs=2 и новый выходной каталог. Пример общего API:
../../docs/model_workflows.md, раздел «Запуски по одной эпохе».

Во время работы результаты появляются по мере завершения соответствующих этапов.
validation.json повторно использует отчёт уже выполненной epoch-end валидации;
отдельного второго полного прогона validation нет.
