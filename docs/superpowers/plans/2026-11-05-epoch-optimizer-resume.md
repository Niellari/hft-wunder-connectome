# Epoch Optimizer Resume Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [x]`) syntax for tracking. Native execution is recommended; execution starts after the user's plan review.

**Goal:** Продолжать обучение со следующей эпохи с сохранёнными весами, AdamW и генераторами случайных чисел.

**Architecture:** Дополнить существующие TrainingState и бинарный контейнер checkpoint. Общий fit восстанавливает payload перед первым обучающим шагом, а epoch-end checkpoint сохраняет его после валидации. Модели определяют только свою сеть и обработку группы батчей.

**Tech Stack:** Python 3.11+, PyTorch AdamW, Hydra/OmegaConf, pytest, Ruff; существующий uv workflow.

**Spec:** [Согласованный дизайн](../specs/2026-11-05-epoch-optimizer-resume-design.md).

## Global Constraints

- Ветка `AK_research`; существующий checkout. Общее ядро предназначено для последующего PR; participant-папки не затрагивать.
- Существующие модули: `models/training.py` — цикл, AdamW/RNG и проверки; `models/artifacts.py` — атомарное чтение/запись; `models/base.py` — приватные resume-поля. Новые Python-модули ядра не нужны (PROCESS-03).
- Новый epoch-end checkpoint: artifact format 4, TrainingState format 3, `continuation_mode="restore_optimizer"`. Обычный inference artifact и промежуточный checkpoint: прежний artifact format 3, TrainingState format 2 / `fresh_optimizer`.
- Ровно `weights.pt` и `metadata.yaml`; загрузка через `weights_only=True`. Текущие и лучшие веса раздельно в одном контейнере.
- Полное сохранение автоматически после эпохи; новых точек сохранения и параметров конфига нет. Нужны прежние `checkpoint_dir` и validation.
- `training.epochs` — общее целевое число; продолжение допускает увеличение epochs, смену устройства и новый выходной каталог. Прежние ограничения данных и training-параметров сохраняются.
- Не менять архитектуры, predict/ONNX/ZIP-контракт, зависимости или логику реестра; не начинать полное обучение.
- Тесты по AAA; новые сценарии сначала RED, затем GREEN. Пользовательские артефакты не перезаписывать.
- Commit/push/merge не входят в реализацию; поручение на предыдущие четыре коммита уже выполнено. Результаты разработки отразить в CHANGELOG и плане.

## Review Focus

- Создание сети и predictor при load/validation расходует RNG: восстановление перед обучением должно нейтрализовать создание сети, но учитывать выполненную валидацию (Task 2).
- Лучшая эпоха отличается от последней: AdamW должен соответствовать `current`, а прежний `best` должен пережить продолжение и ухудшение (Task 2).
- CUDA→CPU и CPU→CUDA: перенос моментов AdamW не должен ошибочно переносить scalar step на неподходящее устройство; невосстановимую CUDA RNG обозначить предупреждением (Tasks 1/3).
- Пустое состояние неиспользуемого параметра допустимо; перепутанный порядок параметров, неверные формы или NaN накопителей должны отклоняться до обновления (Task 1).
- Повреждение payload не должно превращаться в fresh AdamW, а исключение записи не должно повреждать предыдущий checkpoint (Tasks 1/2).

---

### Task 1: Versioned optimizer/RNG payload and persistence

**Files:** Modify `src/hft/models/training.py`, `src/hft/models/artifacts.py`, `src/hft/models/base.py`; test `tests/test_checkpoint_state.py`, `tests/test_checkpoints.py`.

**Interfaces:**
- TrainingState принимает только пары `(2, "fresh_optimizer")` и `(3, "restore_optimizer")`; для второй требуется граница завершённой эпохи (`next_epoch >= 2`, `next_batch_index == 0`). Остальные поля и проверки остаются прежними.
- Приватные функции в training.py: `_capture_resume_payload(network: nn.Module, optimizer: torch.optim.Optimizer, device: torch.device) -> dict`, `_validate_resume_payload(payload: Mapping, network: nn.Module) -> dict`, `_restore_resume_payload(payload: Mapping, network: nn.Module, optimizer: torch.optim.Optimizer, device: torch.device) -> None`.
- Payload содержит `optimizer`, `rng`, `parameter_names`, `device`. optimizer — state_dict AdamW; parameter_names — упорядоченный список имён network.named_parameters(). device фиксирует тип, индекс и число CUDA-устройств при сохранении. rng содержит Python random, NumPy legacy RNG, torch CPU и CUDA states при CUDA-обучении. Кодировать NumPy-состояние простыми структурами, без pickled NumPy objects; тензоры сохранять CPU-копиями.
- `save_model(..., resume_payload: Mapping | None = None)` публикует format 4 только для restore_optimizer; loader поддерживает 3/4 и проверяет соответствие format/state/payload. PyTorchModel хранит `_resume_payload = None` до загрузки; существующий `_save_checkpoint(..., **reports)` передаёт payload.

- [x] Написать `test_epoch_state_roundtrip` / `test_epoch_state_rejects_mid_epoch_cursor`: новый state round-trip; сочетания версий/режимов и cursor вне границы эпохи вызывают ValueError. Старый make_state остаётся format 2.
- [x] Написать `test_optimizer_rng_payload_roundtrip`: выполнить реальный AdamW step, сохранить payload в checkpoint, torch.load(weights_only=True); сравнить moments, step, имена, current/best и следующие random/NumPy/torch draws после восстановления; assert ровно два файла.
- [x] Написать параметризованный `test_epoch_payload_rejects_corruption`: отсутствует optimizer/RNG, перемешаны имена, неверная форма moments, отрицательный/nonfinite step, NaN/Inf moments или невалидный RNG → ValueError. Отдельно разрешить отсутствие state у параметра, который не получил градиент.
- [x] Написать `test_epoch_payload_is_independent_snapshot` и расширить atomic-write test: последующие optimizer.step/RNG draws не меняют уже захваченный payload; сбой torch.save не меняет прежний checkpoint.
- [x] Запустить через uv `pytest tests/test_checkpoint_state.py tests/test_checkpoints.py -q`; подтвердить RED на новых требованиях, без ошибок подготовки тестов.
- [x] Реализовать указанные интерфейсы в существующих модулях. Валидация сверяет param_groups, отображение параметров, допустимые AdamW state keys, формы и конечность значений, RNG-структуры на локальных генераторах без изменения глобального RNG. Пустое state неиспользуемого параметра разрешено; пропуски обязательного payload нового формата запрещены.
- [x] Восстанавливать optimizer через load_state_dict с правилами AdamW для step и моментов; глобальный RNG менять только при вызове restore из fit. При несовместимых CUDA-устройствах восстановить применимую часть и предупредить. CPU-only загрузка не инициализирует CUDA.
- [x] Запустить через uv `pytest tests/test_checkpoint_state.py tests/test_checkpoints.py tests/test_artifacts.py -q`; получить GREEN, включая прежние format-3 round-trip и ошибку неподдерживаемого format 2 артефакта.

### Task 2: Epoch-end capture and continuation in the shared fit

**Files:** Modify `src/hft/models/training.py`; test `tests/test_training_resume.py`, `tests/test_training_monitoring.py`, `tests/test_deeplob_training.py`.

**Interfaces:**
- Существующий `fit_model` использует Task 1 helpers. Closure checkpoint получает приватный keyword `restore_optimizer: bool = False`; epoch-end вызов передаёт True, initial/mini вызовы остаются False.
- Resume payload восстанавливается после создания сети/AdamW, выбора validation sample и progress setup, до training loop. Только новый format 4 восстанавливает AdamW; legacy resume выдаёт одно понятное предупреждение и сохраняет прежний fresh-optimizer путь.
- Приватный `_resume_payload` очищается вместе с другими использованными resume-полями после успешного восстановления. Отказ в проверках происходит до optimizer.step.

- [x] Написать `test_epoch_resume_matches_uninterrupted_adamw`: реальные одинаковые данные, seed, chunk/group settings; сравнить непрерывные 2 эпохи и 1 эпоху → load epoch checkpoint → epochs=2. Проверить последние checkpoint weights и optimizer state с rtol=0/atol=0 на CPU, best weights, counters/selected epoch и численные поля истории; исключить времена и пути.
- [x] Написать `test_epoch_resume_restores_random_operations`: тестовая PyTorchModel в том же test-модуле использует dropout и Python/NumPy randomness в batch recipe, predictor constructor расходует RNG. Оба сценария стартуют с одинаковыми RNG; после загрузки намеренно сделать посторонние draws. Сравнение последних весов и следующих draws должно быть точным после продолжения. Использовать локальные fixtures и существующий контракт fit_batch, без нового core-модуля.
- [x] Написать `test_epoch_resume_keeps_previous_best`: худшая вторая эпоха оставляет best первой, при этом optimizer связан с current второй. Проверить итоговый inference artifact не содержит resume payload и сохраняет format 3.
- [x] Расширить legacy/intermediate resume tests: mini checkpoint остаётся fresh_optimizer и выдаёт предупреждение; старый epoch-end format 3 так же читается; epoch-end нового цикла получает format 4. Подтвердить, что обычный inference load→fit по-прежнему начинает fresh fit.
- [x] Написать `test_invalid_epoch_payload_prevents_updates`: spy optimizer.step и несовместимые данные/config или повреждённый payload; assert step не вызван. Сохранить проверки нового checkpoint_dir, неизменного batch_size и общего epochs.
- [x] Запустить через uv `pytest tests/test_training_resume.py tests/test_training_monitoring.py -q`; наблюдать содержательный RED новых сценариев.
- [x] Подключить capture после epoch validation / выбора best и до сериализации checkpoint; сохранить текущие веса до финального возврата best в сеть. Подключить restore без повторной инициализации network и без отдельного цикла обучения. Обновить только затронутые существующие assertions о версии epoch checkpoints.
- [x] Запустить через uv `pytest tests/test_training_resume.py tests/test_training_monitoring.py tests/test_checkpoints.py tests/test_deeplob_training.py -q`; получить GREEN.

### Task 3: CUDA/deployment verification and usage documentation

**Files:** Modify `tests/test_training_resume.py`, `tests/test_deeplob_export.py` при необходимости, `docs/model_workflows.md`, `CHANGELOG.md`, этот план. Локальные smoke config/results — только в ignored outputs.

**Interfaces:** Прежние load_model, model.fit, model.save и build_submission. Команды используют существующие model loader и training.epochs; новые CLI flags не вводятся.

- [x] Добавить CUDA-gated тест продолжения после эпохи: небольшой реальный шаг AdamW, save/load на CPU, продолжение на CUDA; проверить moments/step перед первым обновлением и конечность весов. На CPU-only окружении skip; в отдельном существующем CUDA-окружении тест должен выполняться.
- [x] Добавить CPU→CUDA / CUDA→CPU сценарии с предупреждением о невосстановимой части RNG; проверить возможность продолжения и отсутствие ошибочного scalar-step device. Побитового совпадения разных устройств не требовать.
- [x] Проверить build_submission из нового epoch checkpoint и из итогового обычного artifact; загрузка на CPU, isolated runtime parity, отсутствие optimizer/RNG в ZIP. Прогнать registry tests: реестр принимает новый checkpoint через общий loader и сохраняет checksum без изменения собственной схемы.
- [x] Дополнить model_workflows: один запуск epochs=1, загрузка `checkpoints/run-1/batch-...`, второй запуск epochs=2 в новом каталоге; объяснить current/best, legacy warning и поведение смены device. Не повторять словарь терминов или participant-specific defaults.
- [x] Обновить CHANGELOG только фактически полученными результатами и ограничениями; отметить исполненные пункты плана.
- [x] Запустить `uv run pytest -q` в выбранном окружении, scoped `uv run ruff check ...`, `uv run ruff format --check ...`, `git diff --check`. При отдельном окружении использовать установленный uv с `run --no-project --python "$TASK_PYTHON" ...`; переменная задаётся при исполнении, общие зависимости не менять.
- [x] Выполнить короткий реальный DeepLOB v4 CUDA smoke с новым checkpoint и сборкой CPU ZIP; результаты и конфиг записать в ignored outputs, без полного обучения и без отправки на сайт.
- [x] Применить requesting-code-review: один независимый итоговый обзор согласованной области, исправить существенные замечания с воспроизведением и необходимой повторной проверкой. Предпочтительный метод исполнения — native в этом чате, без отдельных implementer-агентов для каждой задачи.
- [x] Сообщить изменения, фактические проверки и ограничения; дать ссылки на пример продолжения и smoke-отчёт. Commit/push выполнять только по новому поручению.

## Self-review

Spec coverage: versions/persistence/RNG/atomicity — Task 1; epoch continuation,
legacy и current/best — Task 2; CPU/CUDA, submission, registry и инструкция — Task 3.
Пять Review Focus имеют конкретные проверки в соответствующих задачах.
Общие обязанности размещены в существующих модулях. Новых core-модулей,
конфигов, зависимостей и отдельного fine-tuning режима не требуется.

## Progress

- [x] Дизайн согласован пользователем 2026-11-05.
- [x] План подготовлен и проверен на покрытие дизайна.
- [x] План и способ исполнения подтверждены пользователем.
- [x] Реализация и проверки завершены.

## Итог исполнения

Реализация завершена 2026-11-05 в существующих модулях. CPU: 343 passed,
3 skipped; CUDA: 3 passed отдельно. Полная collection: 346. Две группы финального
CPU-прогона не пересекаются и покрывают все тесты. Независимое ревью: исправлены
пустой AdamW state и невалидная длина CUDA RNG, регрессии RED→GREEN.
Реальный v4 CUDA smoke сохранил AdamW 79→158; оба CPU ZIP проверены.
Подробный журнал и результаты: `outputs/deeplob-v4-epoch-resume-20261105/verification/`;
финальный smoke: `outputs/deeplob-v4-epoch-resume-20261105/final-verification/results.json`.
Изменения реестра моделей, обнаруженные параллельно, сохранены. Commit/push не выполнялись.
