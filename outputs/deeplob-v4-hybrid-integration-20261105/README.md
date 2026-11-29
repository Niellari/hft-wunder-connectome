# Внедрение гибридной векторизации DeepLOB

Изменена существующая `_CausalFeatureBranch` в `src/hft/models/deeplob.py`.
Чанки T>1 используют векторизованные лаги и параллельный EMA scan. T<=1 идёт
по сохранённому исходному телу расчёта. Внешние признаки, MLP, параметры,
буферы, упаковка истории и форматы артефактов сохраняются. Общее поведение
относится к v4/v5; версии без дополнительной ветки не затрагиваются.

## Проверки совместимости

- `before-v4.onnx` и `after-v4.onnx` побитово равны, SHA256
  `d1517746c1388816653fc73dd5cf087f732eec5adbb6c41d79c8923489a87072`.
- `before-v5.onnx` и `after-v5.onnx` побитово равны, SHA256
  `0db27b362d2647bee5fb50b795edd335604461a391aeee816c3c87ebe7256ad4`.
- `submission.zip` собран из старого v4 artifact и прошёл изолированную проверку.
- Старый epoch checkpoint v4 загружен с полным состоянием AdamW/RNG и продолжен
  на одном реальном train-батче и одном valid-батче. AdamW 79→158, новый checkpoint
  `continued/batch-0000000002` готов к эпохе 3. Два исходных файла не изменялись.

Эталоны захвачены до правки ядра. В `before/` исходники на момент старта;
копия теста имеет расширение `.py.snapshot`, чтобы pytest не собирал её.
Начальный невалидный прогон с автоматически обнаруженным snapshot сохранён как
`remaining-snapshot-discovery.*`; он исключён из итогового результата.

`compatibility.py` использует `config.yaml` через OmegaConf. Фазы однократные,
выходные артефакты не перезаписываются:

```bash
uv run --no-project --python /home/andrey/.cache/connectome-v4-cuda/bin/python python outputs/deeplob-v4-hybrid-integration-20261105/compatibility.py prepare
uv run --no-project --python /home/andrey/.cache/connectome-v4-cuda/bin/python python outputs/deeplob-v4-hybrid-integration-20261105/compatibility.py exports
uv run --no-project --python /home/andrey/.cache/connectome-v4-cuda/bin/python python outputs/deeplob-v4-hybrid-integration-20261105/compatibility.py resume
```

Prepare выполнялась до внедрения; exports/resume после. При повторе выбирать
новую папку для скрипта и результатов, сохранять исходные эталоны отдельно.

## Проверки реализации

Базовые 57 тестов пройдены до изменения. Новые operation-growth тесты сначала
упали на исходном коде: 1490→11794 операции при T64→512. После изменения проходят.
NumPy oracle, смешанные чанки1/3/7/16/64/256/1/128/165, pure EMA/delta схемы,
reset, независимые батчи, причинность, обучение MLP и экспорт проверены.
Небольшая погрешность EMA от порядка суммирования проверяется при rtol1e-5,
atol1e-6; точные проверки повторного прохода остаются точными.

Независимое read-only ревью не выявило замечаний. Дополнительно ревьюер
выполнил 144 случая с частично заполненной историей, разными длинами чанков и
требующими градиента входами: max error 2.384e-7, признаки/история detached.

Итоговые CPU-тесты разделены на непересекающиеся наборы: шесть файлов
DeepLOB/checkpoint/resume (`targeted.log`) и остальные тесты (`remaining.log/xml`).
`collection.log` содержит все node ID; `verify_evidence.py` проверяет покрытие,
JUnit, неизменность diff, веса, байты ONNX и старый resume. CUDA-проверки —
`cuda.log/xml`. Итог — `verification.json`: 353 CPU-теста и 3 CUDA-сценария прошли;
все 356 собранных случаев покрыты. Ruff check/format и git diff check прошли.

Производительность измерялась ранее в
`outputs/deeplob-v4-vectorization-20261105/REPORT.md`: это отдельный эксперимент.
Здесь проверяется внедрение того же алгоритма; A/B качества не выполняется.
Процессы старого полного запуска сохраняют ранее загруженный Python-код;
новая реализация применяется в новых процессах.
