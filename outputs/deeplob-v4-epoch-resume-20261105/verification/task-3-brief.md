 CUDA/deployment verification and usage documentation

**Files:** Modify `tests/test_training_resume.py`, `tests/test_deeplob_export.py` при необходимости, `docs/model_workflows.md`, `CHANGELOG.md`, этот план. Локальные smoke config/results — только в ignored outputs.

**Interfaces:** Прежние load_model, model.fit, model.save и build_submission. Команды используют существующие model loader и training.epochs; новые CLI flags не вводятся.

- [ ] Добавить CUDA-gated тест продолжения после эпохи: небольшой реальный шаг AdamW, save/load на CPU, продолжение на CUDA; проверить moments/step перед первым обновлением и конечность весов. На CPU-only окружении skip; в отдельном существующем CUDA-окружении тест должен выполняться.
- [ ] Добавить CPU→CUDA / CUDA→CPU сценарии с предупреждением о невосстановимой части RNG; проверить возможность продолжения и отсутствие ошибочного scalar-step device. Побитового совпадения разных устройств не требовать.
- [ ] Проверить build_submission из нового epoch checkpoint и из итогового обычного artifact; загрузка на CPU, isolated runtime parity, отсутствие optimizer/RNG в ZIP. Прогнать registry tests: реестр принимает новый checkpoint через общий loader и сохраняет checksum без изменения собственной схемы.
- [ ] Дополнить model_workflows: один запуск epochs=1, загрузка `checkpoints/run-1/batch-...`, второй запуск epochs=2 в новом каталоге; объяснить current/best, legacy warning и поведение смены device. Не повторять словарь терминов или participant-specific defaults.
- [ ] Обновить CHANGELOG только фактически полученными результатами и ограничениями; отметить исполненные пункты плана.
- [ ] Запустить `uv run pytest -q` в выбранном окружении, scoped `uv run ruff check ...`, `uv run ruff format --check ...`, `git diff --check`. При отдельном окружении использовать установленный uv с `run --no-project --python "$TASK_PYTHON" ...`; переменная задаётся при исполнении, общие зависимости не менять.
- [ ] Выполнить короткий реальный DeepLOB v4 CUDA smoke с новым checkpoint и сборкой CPU ZIP; результаты и конфиг записать в ignored outputs, без полного обучения и без отправки на сайт.
- [ ] Применить requesting-code-review: один независимый итоговый обзор согласованной области, исправить существенные замечания с воспроизведением и необходимой повторной проверкой. Предпочтительный метод исполнения — native в этом чате, без отдельных implementer-агентов для каждой задачи.
- [ ] Сообщить изменения, фактические проверки и ограничения; дать ссылки на пример продолжения и smoke-отчёт. Commit/push выполнять только по новому поручению.

