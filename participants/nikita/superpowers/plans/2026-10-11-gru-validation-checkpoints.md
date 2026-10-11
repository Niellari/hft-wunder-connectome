# GRU Validation and Checkpoints Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Добавить наблюдение за validation внутри эпохи, сохраняемые промежуточные модели и продолжение с соответствующей позиции train с новым AdamW.

**Architecture:** Расширить существующий GRU fit, сохранив его обычный режим. SequenceDataset отвечает за выбор и позицию чтения; отдельные небольшие модули отвечают за состояние, публикацию артефактов и validation текущих весов. Workflow и notebook используют один помощник подготовки входов.

**Tech Stack:** Python >=3.11, PyTorch, NumPy, PyArrow, Hydra/OmegaConf, pytest, ruff, uv; новые зависимости не добавляются.

**Spec:** [Одобренная спецификация](../specs/2026-10-11-gru-validation-checkpoints-design.md), исходный коммит `8dad3bb`; пользователь одобрил её 2026-10-11.

Статус: план подготовлен для ревью; способ исполнения ещё не выбран.
Рабочий каталог: `wunder-connectome-gru-validation`, ветка `feat/gru-validation-checkpoints`.

## Global Constraints

- Батч — один `seq_ix`; чанк — часть батча длиной `chunk_length` строк.
- При новом запуске mini-validation выполняется до первого шага оптимизатора, с глобальным счётчиком `train_batches_seen=0`.
- Далее она выполняется каждые 1000 завершённых train-батчей. Счётчик продолжается между эпохами.
- Один раз выбираются 50 уникальных validation `seq_ix` без повторений, случайно из всего validation, с отдельным фиксированным seed.
- Сохраняется сам список ID. Все дальнейшие проверки и продолжения запуска используют его; выборка заново не разыгрывается.
- Дополнительные сохранения весов выполняются каждые 100 батчей независимо от mini-validation.
- Полная validation остаётся в конце каждой эпохи, если передан `val_data`.
- Bootstrap, автоматическая остановка и изменение алгоритма TBPTT в эту задачу не входят.
- Shared defaults: `validation_every_batches=0`, `checkpoint_every_batches=0`; data defaults: размер 50, seed 42; пути `outputs.checkpoints=null`, `resume_from=null`.
- Продолжение использует сохранённые веса и новый AdamW, без состояния прежнего оптимизатора. Состояние генераторов случайных чисел не восстанавливается.
- Продолжение внутри чанка или строки не поддерживается. `training.epochs` — общее целевое число эпох.
- Старые fit-вызовы, артефакты версии 1, inference и submission сохраняют совместимость. Ядро не зависит от `participants/`.
- Все пути разрешаются относительно `project_root`. Опубликованные сохранения не изменяются; продолжение пишет в новый каталог.
- Позиция публикуется в `<checkpoint_dir>/batch-{train_batches_seen:010d}/`; например, `batch-0000001000`. При выключенных новых режимах сохранения в конце эпохи не создаются.
- Действующий ноутбук и его результаты не редактировать и не перезапускать. Долгий реальный train и полный проход по реальной validation не запускать.
- Изменения общего проекта идут через ветку и PR; merge без согласования команды не выполнять.

## Review Focus

1. Файлы Parquet без statistics, произвольные ID и внешняя маска: выборка и курсор сохраняют порядок и читают только нужные признаки — Task 1.
2. Сохранение посреди интервала логирования или при `log_every_sequences=0`: итог эпохи учитывает данные до продолжения — Tasks 2, 5.
3. Общая граница mini-validation, сохранения и конца эпохи: один артефакт содержит обе оценки и курсор следующей эпохи — Task 4.
4. Изменённые данные или повреждённое состояние: продолжение отклоняется до обновления весов; незавершённая запись не портит прошлый артефакт — Tasks 3, 5.
5. Худшая полная validation после продолжения при лучшей mini-validation: возвращаются прежние лучшие полные веса, а для продолжения сохраняются текущие — Task 5.

## Files and Responsibilities

| Файл | Ответственность |
|---|---|
| `src/hft/data/index.py` (новый) | Индекс ID/row group и описание неизменности Parquet без чтения признаков |
| `src/hft/data/datasets.py`, `masks.py` | Выборка и чтение с позиции, проверки маски |
| `src/hft/models/training.py`, `progress.py` | Интервалы и сериализуемая накопленная статистика |
| `src/hft/models/checkpoint_state.py` (новый) | Версионированное состояние и проверка совместимости продолжения |
| `src/hft/models/checkpoints.py` (новый), `artifacts.py` | Атомарное сохранение и загрузка модели вместе с состоянием |
| `src/hft/models/monitoring.py` (новый) | Расписание проверок и evaluation независимого снимка весов |
| `src/hft/models/gru.py`, `base.py` | Оркестрация fit и новые необязательные аргументы |
| `src/hft/models/inputs.py` (новый), `__init__.py` | Общий публичный помощник для workflow и notebook |
| `src/hft/scripts/workflows.py`, конфиги | Подготовка входов и путей, запуск прежнего и нового режимов |
| `docs/model_workflows.md`, participant README/CHANGELOG | Использование для следующего запуска и ограничения продолжения |

Тесты добавлять рядом с соответствующим контрактом. `GlobalAccumulator`
использовать с прежней арифметикой; не менять общие metric-функции.

## Execution Environment

До изменений выполнить baseline проверки в изолированной ветке. Можно
использовать зависимости существующего окружения без его синхронизации.
Для каждого нового PowerShell-процесса проверки задать:

```powershell
$env:UV_PROJECT_ENVIRONMENT = (Resolve-Path ../wunder-connectome/.venv).Path
$env:PYTHONPATH = (Resolve-Path src).Path
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
uv run --no-sync python -c "import hft; print(hft.__file__)"
```

Импорт должен указывать на `wunder-connectome-gru-validation/src/hft`, а не
на основной checkout. Все `uv run --no-sync` ниже выполнять с этими переменными.
Не запускать `uv sync` против заимствованного окружения. Исходные failures
записать отдельно; не исправлять посторонний код ради зелёного отчёта.

### Task 1: Индекс, выборка и позиция чтения

**Files:** Create `src/hft/data/index.py`, `tests/test_sequence_selection.py`; modify `src/hft/data/datasets.py`, `src/hft/data/masks.py`, `tests/conftest.py`.

**Interfaces:**
- `ParquetSequenceIndex(path: Path)` в `index.py`: `sequence_ids: tuple[int, ...]` в порядке файла, `groups: dict[int, int]`, `describe() -> dict`.
- Дополнить `SequenceDataset.__init__` необязательным `seq_ids: Sequence[int] | None = None`.
- Добавить `sequence_ids: tuple[int, ...]`, `iter_from(start_batch: int) -> Iterator[SequenceBatch]`, `select(seq_ids: Sequence[int]) -> SequenceDataset`, `sample(count: int, seed: int) -> SequenceDataset`, `describe() -> dict`.
- `sequence_ids` описывает выбранный набор до позиции продолжения. Фильтрация применяется в порядке файла, затем `max_sequences`; `iter_from` не изменяет этот набор. `__iter__` соответствует `iter_from(0)`.

- [ ] **Step 1: Написать failing tests** `test_sample_50_is_fixed`, `test_selection_reads_only_selected_features`, `test_iter_from_skips_feature_reads`, `test_index_without_statistics`, `test_selection_with_external_mask`.
  Для выборки 50 создать fixture `write_sequence_index` с 60 row groups по
  20 000 ID без массивов признаков; для полноценного чтения использовать
  существующий `write_sequences` с тремя батчами. Проверки:

```python
sample = SequenceDataset(index_path).sample(count=50, seed=42)
assert len(sample.sequence_ids) == len(set(sample.sequence_ids)) == 50
assert sample.sequence_ids == SequenceDataset(index_path).sample(50, 42).sequence_ids
assert set(sample.sequence_ids) <= set(range(60))
assert [b.seq_ix for b in data.select([33, 11])] == [11, 33]
assert [b.seq_ix for b in data.iter_from(2)] == [33]
```

  Spy на `read_row_group` должен различать чтение `seq_ix` для индекса и чтение
  признаков: последнее происходит только для выбранных/непропущенных групп.
  Добавить ошибки duplicate/unknown ID, count больше источника, bool/отрицательных
  count/seed/start, malformed row groups и отсутствующих ключей внешней маски.
- [ ] **Step 2: Проверить RED:** `uv run --no-sync pytest tests/test_sequence_selection.py -q`; ожидать отсутствующий API, не ошибку fixture/import.
- [ ] **Step 3: Реализовать интерфейсы.** Кэшировать индекс на объекте; statistics использовать только при постоянном ID, подтверждённом отсутствии null-значений и длине группы 20 000, иначе читать только `seq_ix`. Нулевой ID допустим. Проверять дубликаты. Описание файла включает размер, `mtime_ns`, схему, digest упорядоченных ID/групп и лимит; path хранится для диагностики. Для маски аналогично индексировать ID, проверять selected keys и сохранять прежнее полное сопоставление без выборки. Sampling использует отдельный `np.random.default_rng(seed)`, без замены global RNG.
- [ ] **Step 4: Проверить GREEN:** `uv run --no-sync pytest tests/test_sequence_selection.py tests/test_datasets.py -q`; ожидать exit 0 и прежние проверки malformed данных.
- [ ] **Step 5: Commit:** добавить только пути Task 1; `git commit -m "feat: select and seek complete sequence batches"`.

### Task 2: Конфигурация и состояние обучения

**Files:** Create `src/hft/models/checkpoint_state.py`, `tests/test_checkpoint_state.py`; modify `src/hft/models/training.py`, `src/hft/models/progress.py`, `tests/test_training_progress.py`, `tests/test_training.py`.

**Interfaces:**
- `TrainingConfig`: добавить `validation_every_batches: int = 0`, `checkpoint_every_batches: int = 0`, оба целые >=0, bool не принимается; `EpochRecord` не менять.
- `TrainingStatistics.to_state() -> dict`, `TrainingStatistics.from_state(payload: Mapping) -> TrainingStatistics`.
- `_TrainingProgress(training, *, emit: bool = True)`, `to_state() -> dict`, `restore_state(payload: Mapping) -> None`; прежний `start_epoch(epoch)` сохранить.
- `TrainingState` в `checkpoint_state.py`: `to_dict() -> dict`, `from_dict(payload: Mapping) -> TrainingState`.
  Поля: `format_version=1`, `continuation_mode="fresh_optimizer"`, `next_epoch`,
  `next_batch_index`, `next_seq_ix`, `train_batches_seen`, `optimizer_steps`,
  `training_config`, `train_source`, `validation_source`, `monitor_source`,
  `validation_seq_ids`, `validation_sample_seed`, `progress_state`, `history`,
  `validation_history`, `best_score`, `best_epoch`. Счётчик батчей от нуля,
  эпохи от единицы; отсутствие validation/best — `None` и пустые списки.
- `describe_source(data: Iterable[SequenceBatch] | None) -> dict | None`:
  для SequenceDataset использовать Task 1; для других повторно итерируемых
  validation-источников описывать ordered ID, формы и digest масок, сохраняя
  условие неизменности переданных данных. Не собирать признаки в общий массив.
- `check_resume_compatibility(state, *, training: TrainingConfig, train_source: dict, validation_source: dict | None, monitor_source: dict | None) -> None`.

- [ ] **Step 1: Написать failing tests** `test_statistics_continue_after_roundtrip`, `test_progress_restores_partial_log_interval`, `test_state_rejects_invalid_fields`, `test_resume_compatibility_allows_device_and_more_epochs`.
  Создать статистику для одного полного батча, сериализовать/восстановить,
  добавить второй и сравнить MSE/WP/clipping с непрерывным накоплением.
  Сохранять незавершённый интервал логирования (например, 7 батчей при частоте 5).
  Проверить пустое начальное состояние и режим `emit=False`.

```python
restored = TrainingStatistics.from_state(first.to_state())
# Добавить одинаковые данные второго батча в restored и reference.
assert restored.elements == reference.elements
assert restored.clipped_updates == reference.clipped_updates
assert restored.metric.result() == reference.metric.result()
```

  Добавить ошибки NaN/Inf, неверных версий, отрицательных счётчиков,
  повторных validation ID и несовместимых параметров/описаний источников.
- [ ] **Step 2: Проверить RED:** `uv run --no-sync pytest tests/test_checkpoint_state.py -q`.
- [ ] **Step 3: Реализовать состояние.** В TrainingStatistics сериализовать counters и шесть массивов GlobalAccumulator: `weight`, `mean_y`, `mean_p`, `m2_y`, `m2_p`, `cross`, плюс `blocks_seen`, `selected_rows`, `nonempty_blocks`; не менять его арифметику. Progress включает epoch, число батчей эпохи, total/window и накопленное время активной работы. Восстановление проверяет типы, формы `(2,)` и конечность чисел. Разрешить при продолжении только другой device и увеличение epochs в TrainingConfig; runtime-каталог проверяется отдельно. Проверять отсутствие оставшихся эпох и согласованность next ID/cursor с train-описанием.
- [ ] **Step 4: Проверить GREEN:** `uv run --no-sync pytest tests/test_checkpoint_state.py tests/test_training_progress.py tests/test_training.py -q`.
- [ ] **Step 5: Commit:** только пути Task 2; `git commit -m "feat: serialize training position and statistics"`.

### Task 3: Самостоятельные артефакты сохранений

**Files:** Create `src/hft/models/checkpoints.py`, `tests/test_checkpoints.py`; modify `src/hft/models/artifacts.py`, `tests/test_artifacts.py`.

**Interfaces:**
- `read_checkpoint_state(path: Path) -> TrainingState` — чтение только metadata, для подготовки входов.
- `LoadedCheckpoint`: поля `model: GRUModel`, `state: TrainingState`, `best_weights: dict[str, torch.Tensor] | None`.
- `load_checkpoint(path: Path) -> LoadedCheckpoint`.
- `save_checkpoint(model: GRUModel, path: Path, *, state: TrainingState, best_weights: Mapping[str, torch.Tensor] | None = None, mini_report: dict | None = None, full_report: dict | None = None) -> None`.
- Выделить из `save_gru` приватную `_write_gru_contents(model, path: Path) -> None`; она пишет inference-файлы в существующий staging-каталог. Обычный `save_gru` сохраняет прежние проверки и публикацию.

- [ ] **Step 1: Написать failing tests** `test_checkpoint_is_inference_artifact`, `test_checkpoint_preserves_position_and_best_weights`, `test_checkpoint_publish_is_atomic`, `test_checkpoint_rejects_malformed_state`.
  Создать небольшой fitted GRU и согласованное TrainingState из Task 2.
  Проверить совпадение предсказаний через `load_model`, `selected_epoch is None`
  для snapshot, оба отчёта, CPU state_dict, отсутствие optimizer/RNG/градиентов.
  Fault injection на запись файла после создания staging должна оставить
  target отсутствующим и прежний checkpoint неизменным. Непустой target отклонять.

```python
loaded = load_checkpoint(checkpoint_path)
assert loaded.state.train_batches_seen == 1000
assert loaded.state.next_batch_index == 1000
assert loaded.state.continuation_mode == "fresh_optimizer"
assert (checkpoint_path / "validation.json").exists()
assert (checkpoint_path / "full_validation.json").exists()
```

  Для счётчика 1000 здесь создать ID-only metadata-источник по механизму
  Task 1 с 1001 группой, чтобы следующий индекс существовал; признаки не
  записывать и не обучать тысячу батчей. Проверить старый artifact без training_state:
  inference успешен, `load_checkpoint` выдаёт понятную ошибку.
- [ ] **Step 2: Проверить RED:** `uv run --no-sync pytest tests/test_checkpoints.py -q`.
- [ ] **Step 3: Реализовать публикацию.** Временный каталог размещать рядом с target; полностью записать файлы и JSON с `allow_nan=False`, затем rename. Использовать только фиксированные имена `model.pt`/`best_model.pt` и `weights_only=True`; best state_dict проверять на совместимость с архитектурой. Snapshot сохраняется с `selected_epoch=None`, исходная модель не меняется. Связь отчёта с final target задавать до записи. Для `best_epoch != None` best-файл обязателен. Не включать произвольные пути из training_state в операции чтения.
- [ ] **Step 4: Проверить GREEN:** `uv run --no-sync pytest tests/test_checkpoints.py tests/test_artifacts.py -q`.
- [ ] **Step 5: Commit:** только пути Task 3; `git commit -m "feat: publish reusable GRU training checkpoints"`.

### Task 4: Проверки и сохранения внутри fit

**Files:** Create `src/hft/models/monitoring.py`, `tests/test_training_monitoring.py`; modify `src/hft/models/gru.py`, `src/hft/models/base.py`, `src/hft/models/progress.py`.

**Interfaces:**
- Добавить к BaseModel/GRU `fit` параметры `monitor_data=None`, `checkpoint_dir=None`, `resume_from=None`, как в spec; прежние аргументы и результат self сохранить.
- `TrainingSchedule(validation_every_batches: int, checkpoint_every_batches: int)` в `monitoring.py`:
  `should_validate(train_batches_seen: int, *, initial: bool = False) -> bool`,
  `should_save(train_batches_seen: int, *, epoch_end: bool = False, mini_validation: bool = False) -> bool`.
- `evaluate_snapshot(model: GRUModel, data: Iterable[SequenceBatch], *, epoch: int, train_batches_seen: int, artifact: Path, scope: Literal["mini", "full", "limited"]) -> dict`. Report содержит scope, epoch, train_batches_seen, фактические ID/count, official policy, selected_rows, WP t0/t1/weighted_pearson, duration_seconds и artifact. Для ограниченного `val_data` использовать `limited` и указать max_sequences.
- `model.validation_history: list[dict]` — отдельная история проверок; `model.history` остаётся списком EpochRecord.

- [ ] **Step 1: Написать failing tests** `test_exact_default_schedule`, `test_zero_validation_before_first_update`, `test_cadence_counts_batches_across_epochs`, `test_epoch_boundary_publishes_once`, `test_monitoring_preserves_training_state`.
  Проверить точное расписание отдельно, без большого train:

```python
schedule = TrainingSchedule(1000, 100)
assert schedule.should_validate(0, initial=True)
assert not schedule.should_validate(999)
assert schedule.should_validate(1000)
assert schedule.should_save(100)
assert not schedule.should_save(99)
```

  Интеграция: три train-батча, две эпохи, `chunk_length=10000`, интервалы
  validation=2/checkpoint=1, небольшой hidden_size=2. Ожидать mini-проверки
  `[0, 2, 4, 6]`, полные проверки на 3/6 и одну публикацию позиции 6 с двумя
  отчётами и `next_epoch=3, next_batch_index=0`. Проверить 12 optimizer steps,
  прогрев/mask и совпадение с existing evaluate. С отдельным snapshot проверить
  неизменность weights, train mode и torch/NumPy global RNG; logging=0 не
  скрывает mini-validation. Ошибка monitor mask на нулевой проверке не допускает
  ни одного train update. Отчёт ограниченного `val_data` должен иметь
  `scope="limited"`, а не `full`, и содержать фактический лимит.
- [ ] **Step 2: Проверить RED:** `uv run --no-sync pytest tests/test_training_monitoring.py -q`.
- [ ] **Step 3: Реализовать расписание и интеграцию.** Создавать независимый deepcopy текущей модели в eval/inference mode, доступный и для исходных весов; evaluator не менять. При checkpoint-режиме собирать TrainingStatistics даже с выключенным выводом. Счётчики позиции увеличивать после полного батча; optimizer_steps — после успешного step. На последнем батче выполнить назначенную mini-проверку, full validation, историю/best и переход эпохи, затем один save. В прочих позициях объединять mini/periodic save. В конце fit восстанавливать лучшие full-validation веса, но checkpoint содержит текущие веса до этого восстановления. В этом task `resume_from` не игнорировать: до Task 5 явно отклонять его понятной ошибкой.
- [ ] **Step 4: Проверить GREEN:** `uv run --no-sync pytest tests/test_training_monitoring.py tests/test_training.py tests/test_gru.py tests/test_gradient_clipping.py tests/test_training_progress.py -q`.
- [ ] **Step 5: Commit:** только пути Task 4; `git commit -m "feat: monitor validation during GRU training"`.

### Task 5: Продолжение с весами и новым AdamW

**Files:** Create `tests/test_training_resume.py`; modify `src/hft/models/gru.py`, `src/hft/models/checkpoint_state.py`, `src/hft/models/checkpoints.py`.

**Interfaces:** Consumes Tasks 1–4. `fit(..., resume_from=Path(...))` проверяет и загружает LoadedCheckpoint, сохраняет архитектуру текущего экземпляра и его public API; возвращает self с прежним выбором лучших full-validation весов.

- [ ] **Step 1: Написать failing tests** `test_resume_keeps_loaded_weights_and_uses_fresh_adamw`, `test_resume_reads_saved_next_batch`, `test_resume_does_not_repeat_zero_validation`, `test_resume_rejects_changed_sources`, `test_resume_preserves_prior_best_epoch`.
  Прервать короткий test-run после успешно опубликованного checkpoint.
  При продолжении наблюдать веса первого forward и состояние нового optimizer
  до первого step: веса равны checkpoint, `optimizer.state` пуст. First train ID
  равен записанному `next_seq_ix`; пропущенные признаки не читаются.

```python
assert observed_first_train_id == loaded.state.next_seq_ix
assert observed_optimizer_state_before_step == {}
assert resumed.validation_history[0]["train_batches_seen"] == 0
assert sum(r["train_batches_seen"] == 0 for r in resumed.validation_history) == 1
```

  Проверить продолжение из начального checkpoint, середины эпохи и границы
  эпохи; восстановление total/window при логировании 5 и checkpoint=2, а также
  logging=0. Отклонять новые файлы/маски/порядок/лимиты, чужую архитектуру,
  недопустимый курсор, отсутствующий best и epochs без оставшейся работы.
  Отдельный test: full WP=0.5 до остановки, затем full WP=0.1 и mini WP=0.9;
  итог self должен восстановить прежние лучшие веса, свежий checkpoint —
  сохранить текущие. Продолжение не сравнивать на точное равенство с непрерывным
  AdamW-запуском: optimizer/RNG намеренно не восстанавливаются.
- [ ] **Step 2: Проверить RED:** `uv run --no-sync pytest tests/test_training_resume.py -q`.
- [ ] **Step 3: Реализовать продолжение.** Полностью проверить аргументы, источник SequenceDataset, architecture и metadata до изменения сети или первого update. Новый checkpoint_dir должен отличаться от прежнего run-каталога и не содержать сохранений запуска. Загрузить current/best weights и history, восстановить progress/cursor, создать новый AdamW. Первый незавершённый epoch читать через `train_data.iter_from(next_batch_index)`, следующие через обычный iterator. Начинать новый батч с нулевого hidden; не повторять baseline и не принимать место падения за cursor. При fresh fit оставить прежнюю seeded инициализацию. Обновить resolved_config без потери заранее переданных data/output параметров.
- [ ] **Step 4: Проверить GREEN:** `uv run --no-sync pytest tests/test_training_resume.py tests/test_training_monitoring.py tests/test_checkpoints.py tests/test_training.py -q`.
- [ ] **Step 5: Commit:** только пути Task 5; `git commit -m "feat: continue GRU training from saved batch position"`.

### Task 6: Workflow, конфиги и использование в notebook

**Files:** Create `src/hft/models/inputs.py`, `tests/test_training_inputs.py`, `participants/nikita/notebooks/configs/training/gru_monitored.yaml`; modify `src/hft/models/__init__.py`, `src/hft/scripts/workflows.py`, `src/hft/configs/workflow.yaml`, `src/hft/configs/training/default.yaml`, `src/hft/configs/data/connectome.yaml`, `participants/nikita/notebooks/configs/model.yaml`, `participants/nikita/notebooks/configs/data/connectome.yaml`, `participants/nikita/notebooks/configs/training/default.yaml`, `tests/test_configuration.py`, `tests/test_workflows.py`, `docs/model_workflows.md`, `participants/nikita/README.md`, `participants/nikita/CHANGELOG.md`.

**Interfaces:**
- `TrainingInputs` dataclass в inputs.py: `train_data`, `val_data`, `monitor_data`, `training`, `checkpoint_dir`, `resume_from`, `resolved_config`; `fit_kwargs() -> dict` возвращает только аргументы fit после train_data.
- `prepare_training_inputs(cfg: DictConfig) -> TrainingInputs`, export из `hft.models`.
- Consumes Task 1 sampling/selection, Task 2 compatibility metadata, Task 3 `read_checkpoint_state`; не загружает optimizer или веса при выборе validation ID.

- [ ] **Step 1: Написать failing tests** `test_monitor_samples_full_validation_despite_debug_limit`, `test_resume_uses_saved_validation_ids`, `test_paths_and_configs_compose`, `test_workflow_passes_resolved_config_before_fit`.
  С metadata-fixture на 60 ID и `data.max_sequences=1` ожидать один train/val
  батч и 50 monitor ID из всего файла. В resume-test подменить `.sample`
  ошибкой: должен использоваться `.select` с сохранёнными ID. Проверить defaults
  0/0, count=50/seed=42, относительные пути, конфликт disabled validation +
  положительного интервала, missing output dir, разные root/cwd и новый каталог
  resume. Fake model в workflow должен получить full resolved config до fit.

```python
assert inputs.train_data.sequence_ids == (0,)
assert len(inputs.monitor_data.sequence_ids) == 50
assert resumed_inputs.monitor_data.sequence_ids == saved_ids
assert monitored_cfg.training.validation_every_batches == 1000
assert monitored_cfg.training.checkpoint_every_batches == 100
assert cfg.data.validation_sample_batches == 50
assert cfg.data.validation_sample_seed == 42
```
- [ ] **Step 2: Проверить RED:** `uv run --no-sync pytest tests/test_training_inputs.py tests/test_configuration.py -q`.
- [ ] **Step 3: Реализовать inputs и workflow.** В monitor-источник не переносить debug limit; обычные train/val оставить с прежним лимитом. При resume сначала читать state, использовать saved ID и seed, затем проверять совместимость. Поля добавлять через существующие Hydra groups; старые внешние configs без новых полей получают безопасные defaults. В participant default добавить выключенные 0/0, а `gru_monitored.yaml` наследует `/training/gru_cpu@_here_` и включает 1000/100. Каталог checkpoints у участника — `participants/nikita/data/checkpoints/${experiment.name}`, отдельно от outputs.artifact; описать необходимость уникального experiment.name и нового имени при resume. Workflow вызывает prepare_training_inputs, устанавливает resolved_config до fit и сохраняет final artifact по прежнему пути.
- [ ] **Step 4: Добавить docs в той же задаче.** Показать fresh/resume команды и notebook snippet с `inputs = prepare_training_inputs(cfg)`, `model.resolved_config = inputs.resolved_config`, `model.fit(inputs.train_data, **inputs.fit_kwargs())`. Объяснить 50 фиксированных ID, mask, count, новый AdamW, total epochs, перенос cursor/best и debug/full различие. Обновить participant CHANGELOG фактическими результатами; действующий `.ipynb` не менять.
- [ ] **Step 5: Проверить GREEN:** `uv run --no-sync pytest tests/test_training_inputs.py tests/test_configuration.py tests/test_workflows.py -q`.
- [ ] **Step 6: Commit:** только перечисленные пути Task 6; `git commit -m "feat: configure monitored GRU training workflows"`.

### Task 7: Сквозная совместимость и готовность PR

**Files:** Modify `tests/test_end_to_end.py`; при необходимости уточнить `docs/model_workflows.md` по фактическим ограничениям.

**Interfaces:** Публичный workflow и prepare_training_inputs из Task 6, load_model, evaluator и прежний submission builder. Никаких новых model/runtime API.

- [ ] **Step 1: Написать интеграционный тест** `test_checkpoint_resume_validate_and_submission`: два-три synthetic train-батча, monitor размер 1, интервалы 1/1, hidden_size=2, одна целевая эпоха. Выполнить fresh -> промежуточное сохранение -> resume в новый каталог -> final save/load -> official validation -> сборка/extracted submission callback. Проверить cursor, сохранённые monitor ID, оба типа отчётов и совпадение inference с загруженным checkpoint/final artifact. Существующие end-to-end тесты без monitoring сохранить.

```python
assert checkpoint.state.next_batch_index == 1
assert checkpoint.state.train_batches_seen == 1
assert resumed_inputs.monitor_data.sequence_ids == tuple(checkpoint.state.validation_seq_ids)
np.testing.assert_allclose(
    next(loaded_final.predict([batch])).predictions,
    next(trained_final.predict([batch])).predictions,
)
# Существующий submission callback должен совпасть с тем же final predictor.
np.testing.assert_allclose(submission_prediction, model_prediction)
```
- [ ] **Step 2: Выполнить узкую проверку:** `uv run --no-sync pytest tests/test_end_to_end.py -q`; ожидать exit 0. Этот интеграционный тест соединяет уже проверенные компоненты, поэтому отдельный RED ожидается только при обнаруженном дефекте.
- [ ] **Step 3: Выполнить финальные проверки один раз после последнего изменения:**

```powershell
uv run --no-sync pytest -q
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
git diff --check
```

  Сопоставить failures с baseline, устранить дефекты этой задачи и повторить
  затронутые проверки после исправлений. Не заявлять о прохождении скрытого
  test, времени полного train/validation или точном воспроизведении resume.
- [ ] **Step 4: Проверить Spec coverage**: все десять acceptance-пунктов spec покрыты Tasks 1–7; ни optimizer/RNG, ни эксперименты history/update_stride, ни пользовательский ноутбук не вошли в реализацию. Проверить фактический staged diff и чужие исходные изменения.
- [ ] **Step 5: Commit** только интеграционного теста/уточнений docs; `git commit -m "test: verify checkpoint resume workflow compatibility"`.
- [ ] **Step 6: Подготовить PR** по согласованному пути, описать наблюдение внутри эпохи и продолжение с новым optimizer, указать фактические проверки и ограничения. Выполнить независимый review по выбранному способу исполнения, исправить actionable findings, push без force, создать/обновить PR и прикрепить его к чату. PR не сливать.

## Self-Review Coverage

| Требование spec | Задачи |
|---|---|
| Все validation ID, случайная фиксированная выборка и selective I/O | 1, 6 |
| Прогрев, порядок, official mask и global WP | 1, 4, 7 |
| Baseline 0, global интервалы 1000/100 и независимость от logging | 2, 4, 6 |
| Inference artifact, current/best weights, atomic publication, старый формат | 3, 7 |
| Позиция, новый AdamW, статистика, total epochs и no duplicate baseline | 2, 5 |
| Совпадение событий на границе эпохи и full-validation selection | 4, 5 |
| Paths, Hydra, общий notebook/workflow helper и full resolved config | 6 |
| Обратная совместимость и submission | 4, 6, 7 |

Перед исполнением пользователь проверяет этот план и выбирает Native
(`executing-plans`) или Subagent-driven (`subagent-driven-development`).
Рекомендация: Native — задачи последовательно зависят от одного состояния
обучения; сохранение контекста между ними уменьшает повторное изучение
контрактов. Независимый review всей ветки выполнить перед передачей PR.
