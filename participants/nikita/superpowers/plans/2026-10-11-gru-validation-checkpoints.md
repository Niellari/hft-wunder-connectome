# GRU Validation and Checkpoints Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [x]`) syntax for tracking.

**Goal:** Проверять GRU до обучения и каждые 1000 батчей на одних 50 validation-батчах, сохранять после проверки и продолжать через load(path) с новым AdamW.

**Architecture:** Развивать SequenceDataset в datasets.py, TrainingConfig/TrainingState в training.py, сохранение в artifacts.py и цикл в gru.py. Новых Python-модулей ядра и отдельного preparation helper нет; сохранение непосредственно следует за validation внутри fit.

**Tech Stack:** Python >=3.11, PyTorch, NumPy, PyArrow, Hydra/OmegaConf, pytest, ruff, uv; без новых зависимостей.

**Spec:** [Пересмотренная спецификация](../specs/2026-10-11-gru-validation-checkpoints-design.md), редакция 2026-10-14 по замечаниям пользователя.

Текущая редакция: дополнение спецификации от 2026-10-20 одобрено пользователем.
Tasks 7–9 реализованы; результаты и принятые решения находятся в конце плана. Они заменяют
прежние требования об одиночном fit_batch, initial_state в helper и legacy.
Метод исполнения сохраняется: Native в этой ветке и PR #8.

Статус: задачи 1–6 реализованы, проверены и опубликованы в PR #8 (2026-10-15); merge не выполнялся.
Ветка: `feat/gru-validation-checkpoints`, worktree `wunder-connectome-gru-validation`.
Точечное `use_threads=True` уже применено по отдельному запросу: 13 dataset tests прошли.

## Global Constraints

Ниже исходные ограничения; изменения от 2026-10-20 перечислены перед Task 7
и имеют приоритет при конфликте с историческими этапами.

- Батч — один seq_ix до 20 000 строк; чанк — часть длиной chunk_length. TBPTT и train loss не менять.
- Mini-validation: 0 до первого update, затем глобальные 1000, 2000, … через границы эпох.
- Один фиксированный набор 50 ID из всего validation-файла, отдельный seed 42; порядок файла и строк сохраняется.
- Сохранение только после mini-validation и epoch-end validation при заданном checkpoint_dir. На 100/200 нет сохранений.
- Совпавшие mini/epoch-end события публикуют один checkpoint с двумя отчётами.
- TrainingConfig defaults: validation_every_batches=0, validation_sample_batches=50, validation_sample_seed=42.
- Новые конфиги не содержат checkpoint_every_batches, validation_during_fit и resume_from.
- Продолжение: GRUModel.load(path) -> fit; текущие веса и saved cursor, новый AdamW; optimizer/RNG не сохранять.
- Epochs — общее целевое число; продолжение только на границе батча, нулевую validation не повторять.
- Старые fit/inference artifacts сохраняют поведение; новый checkpoint сам содержит состояние для продолжения.
- Пути относительно project_root; старые checkpoints не перезаписывать, продолжение пишет в новый каталог.
- Только существующие src/hft модули, согласно PROCESS-03 в AGENTS.md; новые тесты/YAML допустимы.
- Не менять действующий notebook, пользовательские параметры основного checkout или зависимости; не запускать большой train/validation.
- Работа через ветку и PR, без merge.

## Review Focus

1. Parquet без statistics, произвольные ID и полная внешняя маска: выборка/seek читают нужные признаки и не отвергают лишние mask ID — Task 1.
2. Loaded checkpoint при изменённом файле, маске или лимите: fit отклоняет продолжение до обновления сети — Tasks 2, 5.
3. Mini-validation на последнем батче эпохи: один save, два отчёта и cursor следующей эпохи — Task 4.
4. Остановка посреди log window или logging=0: train MSE/WP/clipping после продолжения включают старую часть эпохи — Tasks 2, 5.
5. После продолжения full WP хуже прежнего, mini WP лучше: итоговые best weights прежние, checkpoint хранит текущие — Tasks 3, 5.

## Existing Files and Responsibilities

| Файл | Логика |
|---|---|
| `src/hft/data/datasets.py` | Индекс внутри модуля, sample/select/seek/describe |
| `src/hft/data/masks.py` | Selected mask keys |
| `src/hft/models/training.py` | Config, TrainingState, совместимость источников |
| `src/hft/models/progress.py` | Сериализация total/window и вывод проверки |
| `src/hft/models/artifacts.py` | Веса/state/reports в одном атомарном сохранении, load |
| `src/hft/models/gru.py`, `base.py` | Fit, выборка, validation и продолжение |
| `src/hft/scripts/workflows.py` | Существующий workflow с новыми параметрами/путями |
| Конфиги, `docs/model_workflows.md`, participant README/CHANGELOG | Новый режим и пример load -> fit |

Не создавать index.py, checkpoint_state.py, checkpoints.py, monitoring.py,
inputs.py, TrainingInputs или универсальный trainer.

## Execution Environment

До feature-изменений выполнить baseline проверку. В каждом PowerShell-процессе:

```powershell
$env:UV_PROJECT_ENVIRONMENT = (Resolve-Path ../wunder-connectome/.venv).Path
$env:UV_CACHE_DIR = Join-Path $env:TEMP "codex-gru-validation-uv"
$env:PYTHONPATH = (Resolve-Path src).Path
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
uv run --no-sync python -c "import hft; print(hft.__file__)"
```

Импорт должен указывать на src/hft этой ветки. Не синхронизировать borrowed env;
не исправлять посторонние baseline failures ради зелёного отчёта.

### Task 1: Развить SequenceDataset

**Files:** Modify `src/hft/data/datasets.py`, `src/hft/data/masks.py`, `tests/conftest.py`; create `tests/test_sequence_selection.py`.

**Interfaces:**
- `SequenceDataset(path: Path, *, mask_path=None, max_sequences=None, seq_ids: Sequence[int] | None = None)`.
- `sequence_ids: tuple[int, ...]`, `select(seq_ids: Sequence[int]) -> SequenceDataset`, `sample(count: int, seed: int) -> SequenceDataset`.
- `iter_from(start_batch: int) -> Iterator[SequenceBatch]`, `describe() -> dict`.
- Приватный индекс остаётся в datasets.py. Позиция относится к effective selection после max_sequences; iter_from не меняет selection.

- [x] **Step 1: Failing tests** `test_sample_50_is_fixed`, `test_selection_reads_only_selected_features`, `test_iter_from_skips_feature_reads`, `test_index_without_statistics`, `test_selection_with_external_mask`. ID-only fixture: 60 row groups по 20 000 ID без признаков; полноценный fixture: три обычных батча.

```python
sample = SequenceDataset(index_path).sample(50, 42)
assert len(sample.sequence_ids) == len(set(sample.sequence_ids)) == 50
assert sample.sequence_ids == SequenceDataset(index_path).sample(50, 42).sequence_ids
assert [b.seq_ix for b in data.select([33, 11])] == [11, 33]
assert [b.seq_ix for b in data.iter_from(2)] == [33]
```

  Spy отличает чтение seq_ix от признаков. Проверить duplicate/unknown ID,
  null/statistics fallback, count>available, bool/отрицательный seed/start/count,
  malformed groups и missing external mask keys.
- [x] **Step 2: RED:** `uv run --no-sync pytest tests/test_sequence_selection.py -q`; отсутствие нового API, не ошибка fixture/import.
- [x] **Step 3: Реализовать интерфейсы.** Индекс кэшируется; statistics достаточны только при постоянном ID, отсутствии null и группе 20 000. Иначе читать seq_ix. Sampling отдельным default_rng; признаки читать с use_threads=True только для нужных групп. Describe: size, mtime_ns, schema, ordered ID/group digest, selection/limit и описание маски. Не вводить цикл импортов datasets <-> masks.
- [x] **Step 4: GREEN:** `uv run --no-sync pytest tests/test_sequence_selection.py tests/test_datasets.py -q`; exit 0.
- [x] **Step 5: Commit** только Task 1: `git commit -m "feat: select and seek complete sequence batches"`.

### Task 2: Config и TrainingState в training.py

**Files:** Modify `src/hft/models/training.py`, `src/hft/models/progress.py`, `tests/test_training.py`, `tests/test_training_progress.py`; create `tests/test_checkpoint_state.py`.

**Interfaces:**
- TrainingConfig добавить три поля: `validation_every_batches: int = 0`, `validation_sample_batches: int = 50`, `validation_sample_seed: int = 42`; bool запрещён, interval/seed >=0, count >0.
- `TrainingState.to_dict() -> dict`, `TrainingState.from_dict(payload: Mapping) -> TrainingState` в training.py.
- Поля: format_version=1, continuation_mode=fresh_optimizer, next_epoch, next_batch_index, next_seq_ix, train_batches_seen, optimizer_steps, training_config, train_source, validation_source, validation_seq_ids, validation_sample_seed, progress_state, history, validation_history, best_score, best_epoch.
- `describe_source(data: Iterable[SequenceBatch] | None) -> dict | None`, `check_resume_compatibility(state, *, training: TrainingConfig, train_source: dict, validation_source: dict | None) -> None` в training.py.
- `TrainingStatistics.to_state() -> dict`, `TrainingStatistics.from_state(payload: Mapping) -> TrainingStatistics` в progress.py.
- `_TrainingProgress(training, *, emit: bool = True)`, `to_state() -> dict`, `restore_state(payload: Mapping) -> None` в progress.py.

- [x] **Step 1: Failing tests** statistics roundtrip, partial log window при 7 батчах/log_every=5, emit=False, invalid state/config и resume compatibility.

```python
cfg = TrainingConfig(validation_every_batches=1000)
assert cfg.validation_sample_batches == 50
assert cfg.validation_sample_seed == 42
restored = TrainingStatistics.from_state(first.to_state())
# После добавления одинакового второго батча:
assert restored.elements == reference.elements
assert restored.metric.result() == reference.metric.result()
```

  Проверить конечность, формы (2,), пустые statistics, версии, дубли ID,
  курсор за источником, отсутствие оставшихся epochs и несогласованные counters.
- [x] **Step 2: RED:** `uv run --no-sync pytest tests/test_checkpoint_state.py -q`.
- [x] **Step 3: Реализовать состояние.** Сохранять counters и шесть массивов GlobalAccumulator weight/mean_y/mean_p/m2_y/m2_p/cross, плюс blocks_seen/selected_rows/nonempty_blocks. Progress хранит epoch, число батчей, total/window и elapsed active fit. EpochRecord и арифметику метрики не менять. Для файлов использовать describe; другие re-iterable источники обычного fit не требуют resume metadata. Продолжение допускает только device и увеличение epochs; seed/count/interval/source/limit неизменны.
- [x] **Step 4: GREEN:** `uv run --no-sync pytest tests/test_checkpoint_state.py tests/test_training.py tests/test_training_progress.py -q`.
- [x] **Step 5: Commit** Task 2: `git commit -m "feat: persist training position alongside configuration"`.

### Task 3: Расширить artifacts.py

**Files:** Modify `src/hft/models/artifacts.py`, `tests/test_artifacts.py`; create `tests/test_checkpoints.py`.

**Interfaces:**
- `save_gru(model, path: Path, *, training_state: TrainingState | None = None, best_weights: Mapping[str, torch.Tensor] | None = None, validation_report: dict | None = None, full_validation_report: dict | None = None) -> None`.
- Прежний `load_model(path: Path)` возвращает GRU; при наличии training_state.json прикрепляет валидированное состояние, best weights и исходный checkpoint path к приватным полям модели для следующего fit.
- Прежний `model.save(path)` остаётся inference save; внутренний fit вызывает расширенный save_gru для checkpoint. Отдельного load_checkpoint API нет.

- [x] **Step 1: Failing tests** checkpoint inference parity, state/best roundtrip, legacy artifact, malformed state и atomic publication. На небольшой модели и согласованном state:

```python
loaded = GRUModel.load(checkpoint_path)
np.testing.assert_array_equal(
    loaded.create_predictor().predict_step(x),
    source_model.create_predictor().predict_step(x),
)
assert (checkpoint_path / "training_state.json").exists()
assert (checkpoint_path / "validation.json").exists()
```

  Проверить selected_epoch=None, CPU tensors, оба reports и отсутствие optimizer/RNG/gradients. Fault injection оставляет старую папку целой и не публикует частичный target. Отсутствующий/несовместимый best при best_epoch — ошибка.
- [x] **Step 2: RED:** `uv run --no-sync pytest tests/test_checkpoints.py -q`.
- [x] **Step 3: Реализовать в artifacts.py.** Все файлы писать в соседний staging, JSON allow_nan=False, затем rename без замены непустого target. Snapshot manifest format_version=1/selected_epoch=None без изменения исходной модели; state version=1. Только фиксированные model.pt/best_model.pt, torch.load(weights_only=True), проверка architecture. Старый artifact без training_state загружается как прежде, без выдуманной позиции.
- [x] **Step 4: GREEN:** `uv run --no-sync pytest tests/test_checkpoints.py tests/test_artifacts.py -q`.
- [x] **Step 5: Commit** Task 3: `git commit -m "feat: save GRU validation checkpoints in existing artifacts"`.

### Task 4: Mini-validation и save в существующем fit

**Files:** Modify `src/hft/models/gru.py`, `src/hft/models/base.py`, `src/hft/models/progress.py`; create `tests/test_training_monitoring.py`.

**Interfaces:**
- BaseModel/GRU `fit(train_data, *, val_data=None, training: TrainingConfig, checkpoint_dir: Path | None = None) -> Self`.
- Приватные методы в gru.py: `_evaluate_validation(self, data, *, epoch: int, train_batches_seen: int, artifact: Path, scope: Literal["mini", "full", "limited"]) -> dict` и `_save_checkpoint(self, path: Path, state: TrainingState, *, validation_report=None, full_validation_report=None, best_weights=None) -> None`.
- `model.validation_history: list[dict]`; EpochRecord/history сохраняют прежний API.
- Mini-источник GRU создаёт из val_data.path/mask_path без max_sequences, fresh sample через TrainingConfig; monitor_data аргумент не вводить.

- [x] **Step 1: Failing tests** нулевая проверка, точное расписание 1000 и отсутствие save на 100/200, global counter через эпохи, epoch boundary one-save, evaluation isolation. Проверить расписание lightweight predicate/spy без тысячи обучаемых батчей.

```python
assert observed_mini_positions == [0, 1000, 2000]
assert 100 not in saved_positions
assert 200 not in saved_positions
```

  Короткая интеграция: три train-батча, две эпохи, interval=2, sample=1,
  chunk_length=10000, hidden_size=2. Mini positions [0,2,4,6], epoch-end 3/6,
  12 optimizer steps. На 6 одна папка с двумя reports, next_epoch=3/index=0.
  Logging=0 не скрывает validation. Невалидная маска на baseline не допускает
  первого train update. Ограниченный val_data даёт scope=limited.
- [x] **Step 2: RED:** `uv run --no-sync pytest tests/test_training_monitoring.py -q`.
- [x] **Step 3: Реализовать в gru.py.** Preflight до обновлений, независимый deepcopy snapshot с доступными исходными весами, существующий evaluate/GlobalAccumulator. Прогрев и mask сохраняются; weights/mode/RNG/hidden train не меняются. После mini-validation сразу _save_checkpoint; на конце эпохи обе проверки/best/history/next cursor предшествуют единому save. Без validation save не выполнять; checkpoint_dir=None сохраняет legacy режим. Собирать epoch statistics при checkpoints даже при logging=0. В конце fit восстановить best epoch-end weights после сохранения текущих.
- [x] **Step 4: GREEN:** `uv run --no-sync pytest tests/test_training_monitoring.py tests/test_training.py tests/test_gru.py tests/test_gradient_clipping.py tests/test_training_progress.py -q`.
- [x] **Step 5: Commit** Task 4: `git commit -m "feat: validate and save GRU during fit"`.

### Task 5: Load -> fit, конфиги и минимальное подключение workflow

**Files:** Modify `src/hft/models/gru.py`, `src/hft/models/training.py`, `src/hft/models/artifacts.py`, `src/hft/scripts/workflows.py`, `src/hft/configs/workflow.yaml`, `src/hft/configs/training/default.yaml`, `src/hft/configs/data/connectome.yaml`, `participants/nikita/notebooks/configs/model.yaml`, `participants/nikita/notebooks/configs/data/connectome.yaml`, `participants/nikita/notebooks/configs/training/default.yaml`, `tests/test_configuration.py`, `tests/test_workflows.py`, `docs/model_workflows.md`, `participants/nikita/README.md`, `participants/nikita/CHANGELOG.md`; create `tests/test_training_resume.py`, `participants/nikita/notebooks/configs/training/gru_monitored.yaml`.

**Interfaces:** Consumes SequenceDataset seek, TrainingState и load_model из Tasks 1–3. Load устанавливает приватный resume state; fit его использует, свежие экземпляры/старые artifacts остаются fresh. Новых функций подготовки входов и аргумента resume_from нет.

- [x] **Step 1: Failing tests** load_keeps_weights, fresh AdamW, saved next ID, fixed validation IDs/no resampling, no repeat baseline, changed source/config, previous best, partial progress и new config/workflow.

```python
model = GRUModel.load(checkpoint_path)
model.fit(train, val_data=valid, training=training, checkpoint_dir=new_dir)
assert observed_first_train_id == expected_next_seq_ix
assert observed_optimizer_state_before_step == {}
assert sum(r["train_batches_seen"] == 0 for r in model.validation_history) == 1
assert monitored_cfg.training.validation_every_batches == 1000
assert monitored_cfg.training.validation_sample_batches == 50
assert monitored_cfg.training.validation_sample_seed == 42
```

  До fit spy на sample должен падать: resume использует select(saved IDs).
  Проверить checkpoint zero/mid/end, logging=0, partial window, changed masks/
  limit/source/architecture, epochs без работы и непустой прежний run-каталог.
  Full score 0.5 до сбоя, затем 0.1 при mini 0.9: итог best прежний, checkpoint
  текущий. Численного совпадения с непрерывным AdamW не требовать.
- [x] **Step 2: RED:** `uv run --no-sync pytest tests/test_training_resume.py tests/test_configuration.py -q`.
- [x] **Step 3: Реализовать продолжение.** Проверять источник/cursor/config/best до изменения сети; не reinitialize loaded checkpoint weights. Создать новый AdamW, восстановить progress/history/best, первый epoch читать iter_from, следующие с начала; hidden=0 на новом батче. Не повторять baseline. Новый каталог не совпадает с прежним, имена batch-{count:010d}; внутренний resume state относится к load и не включает fresh fit автоматически после каждого save.
- [x] **Step 4: Подключить конфиги и существующий workflow.** TrainingConfig получает три monitoring fields; все новые поля sampling в training, не в data. Shared interval=0/checkpoints=null, participant gru_monitored наследует gru_cpu и включает 1000. Новый data.valid=null отключает validation; старый явно переданный validation_during_fit=false принимается workflow как legacy. Удалить этот флаг из новых YAML, обновить tests и docs миграции notebook ячейки для следующего запуска. Передать checkpoint_dir, поставить полный resolved_config до fit и сохранить его data/outputs при дополнении. Для Hydra вызова существующего GRUModel.load пользователь может задать model._target_/model.path; path разрешать относительно project_root в workflow. Нового публичного helper нет.
- [x] **Step 5: Документировать** fresh fit и GRUModel.load(path) -> fit в новый output-каталог, total epochs, фиксированные ID, маску, сброс AdamW и потерю изменений после последнего save. Старый notebook не редактировать. CHANGELOG отражает только фактически выполненные проверки.
- [x] **Step 6: GREEN:** `uv run --no-sync pytest tests/test_training_resume.py tests/test_training_monitoring.py tests/test_configuration.py tests/test_workflows.py tests/test_checkpoints.py -q`.
- [x] **Step 7: Commit** только Task 5: `git commit -m "feat: continue loaded GRU checkpoints with minimal configuration"`.

### Task 6: Малый сквозной тест и PR

**Files:** Modify `tests/test_end_to_end.py`; уточнить `docs/model_workflows.md` только по фактическим ограничениям.

**Interfaces:** Существующие fit/save/load, evaluate и submission builder.

- [x] **Step 1: Написать интеграционный тест** `test_checkpoint_resume_validate_and_submission`: три synthetic train-батча, sample=1, interval=1, hidden_size=2, одна целевая эпоха. Fresh -> сохранить после первого батча -> остановка -> GRUModel.load -> fit в новый каталог -> final save/load -> validation/submission. Проверить cursor/ID/reports/prediction parity. Существующие end-to-end тесты без monitoring сохранить.

```python
assert observed_first_resumed_train_id == second_batch_id
assert selected_validation_ids_after_resume == selected_validation_ids_before
np.testing.assert_allclose(
    next(loaded_final.predict([batch])).predictions,
    next(trained_final.predict([batch])).predictions,
)
assert deployment["isolated_check"] is True
```
- [x] **Step 2: Узкая проверка:** `uv run --no-sync pytest tests/test_end_to_end.py -q`; exit 0. Компоненты уже проверены: RED здесь ожидается только при обнаруженном интеграционном дефекте.
- [x] **Step 3: Финальные проверки** после последнего изменения:

```powershell
uv run --no-sync pytest -q
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
git diff --check
```

  Сопоставить с baseline; исправить дефекты задачи и повторить затронутые
  проверки. Не запускать реальный большой train/validation.
- [x] **Step 4: Coverage/review:** проверить девять acceptance-пунктов spec, отсутствие новых core modules/лишних config fields, сохранность notebook и посторонних изменений. Независимое review всей ветки по выбранному способу исполнения; исправить actionable findings.
- [x] **Step 5: Commit** только Task 6: `git commit -m "test: verify loaded checkpoint training compatibility"`.
- [x] **Step 6: Push/PR** без force, описать validation-only checkpoints и load -> fit с новым AdamW, указать фактические проверки; прикрепить PR к чату, не сливать.

## Self-Review Coverage

| Требование | Задачи |
|---|---|
| Fixed sample, selected I/O, seek/masks/use_threads | 1, 4 |
| Config/state/statistics и source identity | 2, 5 |
| Inference artifact, atomic save, current/best | 3, 6 |
| 0/1000, save только при validation, совпадение событий | 4 |
| Load -> fit, fresh AdamW, cursor/history/best | 5 |
| Новые defaults, legacy consumers, root paths | 5, 6 |
| Existing modules, no helper/resume setting, submission | 1–6 |

Пользователь проверяет пересмотренный API и план, затем выбирает Native
(executing-plans) или Subagent-driven. Рекомендация Native: задачи используют
одни и те же existing modules и состояние; независимый review всей ветки в конце.

## Выполнение 2026-10-15

Реализация размещена в существующих модулях; новых Python-файлов src/hft
и зависимостей нет. Google Python Style Guide и AAA добавлены в AGENTS.md.
Активный notebook и пользовательские настройки основного checkout сохранены.

Базовая проверка: 64 теста прошли. Перед ревью: 129 тестов прошли,
включая load → fit → validation → изолированную сборку submission.
Независимый reviewer gpt-6-astra/xhigh проверил диапазон 04c9b85..b390d25.

После ревью добавлены регрессии на изменённые in-memory validation значения,
несогласованные счётчики total/window, неправильный best относительно истории
и вывод epoch-end validation при отключённых train-логах. Ошибки воспроизведены
до исправлений. Сценарии совместимости разделены по AAA по прямому запросу
пользователя. Второе ревью не запускается; исправления проверяются тестами.

Исходные глобальные проверки ruff остаются с 10 ошибками и 6 файлами,
требующими форматирования. Эти файлы не входят в изменения задачи.
Финальные результаты после исправлений и решения ревью приведены ниже.
Ruling: skill bash workspace helpers fail on Windows drive paths; use native PowerShell equivalents for workspace, brief extraction, ledger and test recording — same contracts, no product changes — cost if wrong: missing execution bookkeeping.
Ruling: run independent read-only review in parallel with the final suite on fixed code commit — reduce idle time; readiness requires both results — cost if wrong: rerun checks if code changes.
Final: Ruling: AAA review suggestion is Minor, but directly covered by the user's latest explicit instruction — split the mixed test now despite the skill's usual minor-deferral rule — cost if wrong: extra test organization only.
Final: Ruling: exact resumed numerical parity — intentionally unavailable with fresh AdamW and no RNG restore — cost: repeated run diverges from uninterrupted training.
Final: Ruling: real-data runtime, memory and mini-validation cost — leave unmeasured without launching the active large experiment — cost: production overhead still requires measurement.
Final: Ruling: CUDA migration — CPU-only validation, no GPU available — cost: actual GPU execution remains unverified.
Final: Ruling: file changes preserving size/time/schema/index — metadata identity is the approved file contract, no full content hash — cost: such changes cannot be detected.
Final: Ruling: concurrent source mutation — retain immutable-source precondition — cost: live edits invalidate the run contract.
Final: Ruling: power loss/concurrent publishers — staging/rename checked, no OS fault campaign — cost: durability/races beyond tested interrupted writes remain unverified.
Final: Ruling: NaN current weights and malformed external-mask ID types — unchanged pre-feature behavior, outside this change — cost: existing malformed-input limitations remain.
Final: Ruling: mutation of network/private resume fields/state dictionaries — outside documented load-to-fit usage — cost: direct mutation can bypass assumptions.
Final: Ruling: retrying a failed resumed model instance — reload the checkpoint as documented — cost: an extra load is required after failure.
Final: Ruling: model.save omits continuation metadata — remains the inference-save API — cost: continue only from validation checkpoints.
Final: Ruling: whole-file index validates unselected groups — retain the agreed source validation — cost: malformed unused groups can reject a selection.
Final: Ruling: selection samples underlying source and ignores debug caps for mini-validation — approved fixed-sample behavior — cost: mini-validation may cover more batches than the epoch debug cap.
Final: Ruling: limited epoch-end validation may choose best weights — supported debug behavior — cost: that best is not selected on the full validation file.
Final: Ruling: active notebook migration — document migration, preserve the running user notebook — cost: user must update old flag references before restarting with new defaults.
Final: Ruling: baseline global lint/format failures — leave unrelated files unchanged — cost: whole-repository lint remains red until separate cleanup.
Final: Ruling: large existing modules — follow PROCESS-03, add no new core modules — cost: modules grow while responsibilities remain cohesive.
Final: fixed changed in-memory validation identity — test_resume_rejects_changed_in_memory_validation RED→GREEN; suite 149/149.
Final: fixed inconsistent partial statistics/window position — test_state_rejects_impossible_partial_counters and test_state_rejects_window_inconsistent_with_logging_position RED→GREEN; suite 149/149.
Final: fixed missing/contradictory best state — test_state_rejects_best_state_inconsistent_with_history RED→GREEN; suite 149/149.
Final: fixed hidden epoch-end validation — test_epoch_validation_prints_with_train_logging_disabled RED→GREEN; suite 149/149.
Final: AAA scenarios split under explicit user requirement; no deferred minors.
Final verification: uv run --no-sync pytest -q → 149 passed, 25 ONNX export warnings, 372.16s. Regression subset 16 passed. Changed Python Ruff check/format: 17/17 clean. Global Ruff retains 10 baseline errors, format retains 6 baseline files outside diff; git diff --check clean. No new core Python modules/dependencies, active notebook unchanged.

PR: https://github.com/NIKITA420240/wunder-connectome/pull/8. Ветка опубликована без force; scratch только этого плана удалён после переноса решений и результатов в Git.

## План пересмотра PR #8 — 2026-10-15

**Spec:** последний раздел согласованной спецификации
2026-10-11-gru-validation-checkpoints-design.md; выбран PyTorchModel + fit_batch.
**Execution:** Native, как в исходной задаче; новый способ исполнения не выбираем.
**Status:** план одобрен; Review Tasks 1–3 завершены; исправления опубликованы в PR #8, все 24 обсуждения закрыты.

### Ограничения пересмотра

- Только существующие core-модули. BaseModel остаётся применим к моделям вне PyTorch.
- Сохранить публичный model.fit(...), predict, create_predictor, save/load и
  семантику seed, chunk_length, 0/1000, fixed ID, best и fresh AdamW resume.
- Сеть создаётся в __init__; fit не заменяет network. Сброс параметров fresh fit
  выполняет общий механизм; loaded checkpoint параметры не сбрасывает.
- Новый artifact: weights.pt + metadata.yaml. Старый формат v1 читается.
- Без большой реальной тренировки, правок активного notebook и его окружения.
- Loguru из комментария пользователя добавить через pyproject.toml + uv.lock;
  сохранить текст статистики и однократный вывод. Это единственная новая зависимость.
- Существующие независимые уточнения уже проверены: 52 + 22 = 74 теста.

### Review Task 1: Общий PyTorch fit и модельный fit_batch

**Files:** models/base.py, models/training.py, models/gru.py, models/progress.py,
models/__init__.py, evaluation/evaluator.py и evaluation/__init__.py;
существующие tests/test_training_monitoring.py, test_training_resume.py,
test_training_progress.py, test_gru.py, test_gradient_clipping.py.

**Interfaces:**
- PyTorchModel(BaseModel): общий fit/save/load; абстрактный
  fit_batch(batch, *, optimizer, training, collect_predictions=True, epoch=0).
- training.BatchTrainingResult(predictions, statistics): предсказания либо None
  и TrainingStatistics с loss_total/elements/updates/clipped_updates/grad_norm_max.
- training.fit(model, train_data, *, val_data=None, training, checkpoint_dir=None)
  возвращает ту же модель; это прежний orchestration без GRU-типов и конструктора.
- training.fit_recurrent_batch(network, batch, *, optimizer, training,
  initial_state, collect_predictions=True, epoch=0) -> BatchTrainingResult.
  TBPTT прежний; initial_state — tensor либо пара tensor для LSTM; detach
  относится к обеим компонентам. Loss остаётся по need_prediction.
- TrainingProgress.add_batch(batch, result) агрегирует шаговую статистику и
  затем использует существующий add_sequence для train WP/логирования.
- evaluation.evaluate_validation(model, data, *, epoch, train_batches_seen,
  artifact, scope) -> dict сохраняет прежний snapshot/официальную маску и отчёт.
- PyTorchModel хранит model_kind и registry: dict[str, type] подклассов для общего save/load;
  GRU задаёт kind=gru. Второй тип проверяется только synthetic тестовым классом.

- [x] **RED:** тесты test_shared_fit_reuses_non_gru_model,
  test_recurrent_batch_accepts_lstm_state,
  test_fresh_fit_keeps_network_identity_and_seed, test_validation_snapshot_is_independent.
  Проверить общий fit, tensor/tuple state, те же числа шагов, сеть не заменяется,
  повторяемость seed, веса/режим/RNG не меняются при validation.
  Для одного fixture-батча и chunk_length=10000 ожидаются:
  `result.statistics.updates == 2`, `result.statistics.elements == 39802`,
  `trained is model`, `id(model.network) == original_network_id`.
- [x] **Run RED:** pytest затронутых tests/test_training_* и GRU/clipping;
  ожидается отсутствие нового PyTorchModel/общих функций.
- [x] **Code:** перенести orchestration и общий recurrent шаг в training.py;
  GRUModel.fit_batch задаёт GRU state и делегирует recurrent helper. Перенести
  безопасный float64 clipping в общий training (совместимый alias старого
  импорта допустим), validation — в evaluator.py. Атомарная запись остаётся
  в artifacts.py; orchestration только собирает данные и вызывает save.
- [x] **GREEN/commit:** новые тесты и прежние monitoring/resume/progress/GRU/clipping
  проходят; commit refactor: share PyTorch training and validation.

### Review Task 2: Два файла и общее сохранение

**Files:** models/artifacts.py, models/base.py; tests/test_checkpoints.py,
test_training_resume.py, test_training_monitoring.py, test_end_to_end.py.

**Interfaces:**
- save_model(model: PyTorchModel, path, *, training_state=None, best_weights=None,
  validation_report=None, full_validation_report=None) -> None.
- metadata.yaml: format_version=2, kind, architecture, feature_columns,
  target_columns, resolved_config,
  selected_epoch/history, TrainingState и mini/full отчёты — один словарь.
- weights.pt: dict с current и необязательным best state_dict; weights_only=True.
- load_model(path) выбирает v2 по metadata.yaml, иначе читает legacy v1.
  Тип v2 берётся из registry, имя GRU не зашито в новый writer/loader.

- [x] **RED:** test_checkpoint_has_two_files,
  test_non_gru_artifact_roundtrip, test_legacy_v1_checkpoint_can_resume,
  test_two_file_checkpoint_keeps_current_and_best, test_checkpoint_publish_is_atomic.
  Типизированный GRUModel.load отклоняет artifact другого зарегистрированного типа.
  Проверить `set(p.name for p in path.iterdir()) == {"weights.pt", "metadata.yaml"}`;
  предсказания второго типа после load совпадают, saved current/best различаются,
  а после сбоя публикации новая директория отсутствует и старый artifact цел.
  Старый v1 fixture создавать явно, а не сохранять новым writer под видом legacy.
- [x] **Run RED:** pytest tests/test_checkpoints.py -q; ожидается отсутствие
  двухфайлового writer и общего dispatch.
- [x] **Code:** единая staging/rename публикация пары; объединить JSON/YAML
  метаданные и отчёты. Legacy reader сохраняет старый contract. Старый save_gru
  при необходимости оставить alias без отдельной реализации. Проверки state,
  best, версии, архитектуры и несовместимых данных не ослаблять.
- [x] **GREEN/commit:** checkpoints + monitoring/resume + end-to-end проходят;
  commit refactor: consolidate generic model artifacts.

### Review Task 3: Интеграция, правила и завершение комментариев

**Files:** pyproject.toml/uv.lock, models/progress.py, scripts/workflows.py,
AGENTS.md, docs/model_workflows.md, participant README/CHANGELOG,
существующие tests/test_workflows.py, test_configuration.py, test_training_progress.py.

- [x] **RED:** общий workflow загружает зарегистрированный не-GRU подкласс;
  Loguru выводит train/validation один раз, log_every_sequences=0 подавляет
  только train, validation остаётся. Проверять наблюдаемый текст через capture,
  не внутренние вызовы logger. Сохранить 1000/50/42 participant default.
- [x] **Code:** разрешение относительного path загрузки не перечисляет GRU
  строкой; поддерживает общий loader и model.load. Loguru подключается через uv,
  borrowed main .venv не синхронизировать; проверки при необходимости запускать
  с отдельным overlay для Loguru. В AGENTS закрепить CRITICAL контракт:
  __init__/forward — сеть, fit_batch — особенности батча, общий fit/save/load —
  PyTorchModel/training/artifacts. Обновить примеры и текущий формат артефакта.
- [x] **GREEN:** targeted pytest, полный pytest, Ruff затронутых файлов,
  git diff --check. Исходные 10 global lint и 6 format ошибок не исправлять.
- [x] **Review/commit/push:** один независимый обзор изменённого контракта;
  исправить реальные дефекты регрессиями, commit, push в тот же PR #8.
  Прочитать все 24 обсуждения повторно и resolve только фактически закрытые.
  Нерешённый вопрос объяснить здесь с примером строки, назначением и вариантами.

Независимые правки перед архитектурным пересмотром: 74 теста прошли
(configuration/state/monitoring — 52; artifacts/progress/workflows — 22).
Ruff check/format восьми затронутых Python-файлов прошли. Архитектурные
обсуждения не закрывать до реализации согласованного пересмотра.

### Review Focus пересмотра

1. LSTM tuple-state и отсутствие GRU-ветвления в общем цикле — Task 1.
2. Fresh fit не меняет объект network, resume сохраняет загруженные веса — Task 1.
3. Чтение старых v1 checkpoints, включая best и partial statistics — Task 2.
4. В одном weights.pt разные current/best после ухудшения validation — Task 2.
5. Generic model.load в CLI, однократные логи и отключённый train вывод — Task 3.

### Проверки реализации пересмотра

Review Task 1: 14bc115, четыре новых RED→GREEN сценария и 79 связанных тестов.
Review Task 2: aa513f4, двухфайловый формат, общий dispatch, 48 интеграционных
тестов и отдельное продолжение старого v1 checkpoint посреди эпохи.
Review Task 3: 27 тестов progress/workflow/configuration; дополнительная
регрессия тихой validation без checkpoint RED→GREEN, семь связанных тестов прошли.
Полный предварительный прогон: 164 passed, 25 ONNX warnings, 427.76s.
Ruff check/format всех 23 изменённых Python-файлов и четырёх документов прошли;
uv lock --check --offline прошёл. Loguru отсутствует в borrowed main .venv;
проверки используют временный uv overlay, пользовательские изменения сохранены.

### Завершение пересмотра

Независимый обзор f5e8291 выявил два Important-дефекта: счётчики обновлений
зависели от recurrent-чанков, validation могла расходовать глобальный RNG.
Неработающий notebook-пример повышен из Minor в Important: копирование
документированного входного сценария завершалось ошибкой до обучения.
Все три замечания исправлены за один проход, без повторного независимого обзора:

- test_custom_batch_recipe_checkpoints_and_resumes: RED→GREEN для середины
  и границы эпохи; поддержан нерекуррентный fit_batch с одним обновлением.
- test_validation_restores_constructor_rng_even_on_error: RED→GREEN
  для успешной проверки и исключения; проверены Python/NumPy/torch CPU RNG.
- test_documented_notebook_example_runs: RED→GREEN; исполняется код из документа.
- test_legacy_v1_keeps_strict_recurrent_update_validation сохраняет прежние
  проверки счётчиков старого GRU-формата.

Итог: 171 passed, 25 предупреждений ONNX export, 407.49s. Команда:
uv run --offline --no-sync --with 'loguru>=0.7.3,<0.8' pytest -q -p no:cacheprovider.
Ruff check/format всех 23 изменённых Python-файлов, формат документов,
uv lock --check --offline и git diff --check прошли. Большое обучение и GPU
не запускались; окружение действующего notebook осталось без Loguru.
Исходные глобальные замечания Ruff вне diff сохранены.

Коммиты реализации пересмотра: 14bc115, aa513f4, f5e8291; исправления
независимого обзора: a27a0be. PR #8 опубликован; GitHub подтвердил
24 resolved, 0 unresolved. Отложенных minor-замечаний нет.
Пользовательская правка «В» в исходной задаче 6 сохранена только в рабочем дереве.

### Решения пересмотра и их ограничения

- Ruling: reuse native PowerShell bookkeeping because skill bash scripts cannot handle Windows drive paths in this environment — same ledger/brief contracts — cost if wrong: execution bookkeeping.
- Review Task 3: started. Ruling: test Loguru through a scoped real sink, preserving application handlers — output contract without global logger reconfiguration — cost if wrong: custom user sinks can intentionally duplicate messages.
- Review Task 3: additional RED unmonitored epoch validation with train output disabled; GREEN seven logging/validation cases. Ruling: use the same evaluate_validation for epoch evaluation with optional artifact and log without creating train statistics when logging is disabled — avoids silent validation and unnecessary prediction collection — ordinary enabled epoch summary remains single output.
- Final: Ruling: overlap the final full verification with one read-only independent review of the finished implementation — 164 prior tests and seven newest regressions already pass, validations are independent — completion and push remain gated on both results.
- Final review: two Important findings accepted (recipe-independent counters, RNG isolation). Ruling: re-grade notebook example from Minor to Important because the documented public entry point raises immediately under participant defaults; include it in the single fix pass. No deferred minors.
- Final: Ruling: actual cumulative optimizer counts belong to EpochRecord, alongside MSE and validation; older records infer their original GRU counts, legacy reader additionally requests original recurrent validation — preserves v1 checks without constraining new fit_batch recipes — cost: an additive optional history field.
- Final: Ruling: isolate Python/NumPy/torch CPU and initialized CUDA RNG during validation, including exceptions; do not persist RNG in checkpoints — protects ongoing fit while retaining approved fresh-AdamW continuation — cost: CUDA preservation implemented but not exercised on hardware.
- Final: Ruling: quick notebook example explicitly overrides mini-validation to zero, matching its one-batch intent; full monitored example already supplies checkpoint_dir — cost: this quickstart does not demonstrate mini-monitoring.
- Final: Ruling: exact uninterrupted resume is outside the approved mode — new AdamW and no persisted RNG are intentional — cost: trajectories differ after continuation.
- Final: Ruling: source identity uses metadata/index and requires immutable files — preserve the agreed contract — cost: coordinated same-metadata content changes are not detected.
- Final: Ruling: staging/rename publication is retained without a power-loss or concurrent-publisher campaign — ordinary interrupted writes are covered — cost: OS durability has not been measured.
- Final: Ruling: real speed, memory and GPU execution remain unmeasured — no large training or GPU run was authorized in this change — cost: deployment performance requires a later experiment.
- Final: Ruling: malformed current weights and external-mask ID types retain their pre-existing handling — the revision does not expand malformed-input scope — cost: invalid data may be rejected later during prediction.
- Final: Ruling: retry an interrupted fit by reloading its checkpoint; private mutation is unsupported and ordinary save creates inference artifacts — preserve documented continuation boundaries — cost: an in-memory failed model is not a safe retry point.
- Final: Ruling: unknown model kinds require an imported registered class — explicit loader contract — cost: generic load cannot auto-import an unknown future plugin.
- Final: Ruling: custom standalone parameters require reset_parameters override — standard layer reset is shared — cost: custom initializer correctness belongs to its model.
- Final: Ruling: validation event and epoch summary may repeat metric values — they report different events and each is emitted once — cost: some textual repetition.
- Final: Ruling: active notebook and unrelated baseline lint remain untouched — preserve running user work and task scope — cost: notebook migration and baseline cleanup remain separate.
- Final: Ruling: retain the worktree while PR review is active and the user-owned plan edit is unstaged — avoid discarding user work — cost: checkout disk usage.

## План дополнения от 2026-10-20

Статус: спецификация и план одобрены пользователем 2026-10-20; Tasks 7–8
завершены; Task 9 реализован, проверен и опубликован в PR #8. Исполнение Native.
Прежние задачи и результаты выше сохраняются как история выполненной работы.

### Global Constraints дополнения

- Вход модели: внешний F, внутренний K может отличаться; производные признаки
  вычисляются внутри forward и экспортируются вместе с сетью. Новые индикаторы
  и автоматический отбор признаков не добавляются.
- data.feature_columns: null использует FEATURE_COLUMNS; явный список задаёт
  порядок чтения. model.input_size: null выводится из датасета в CLI.
- Батч сохраняет значение из Termins.md. training.batch_size=1 по умолчанию,
  положительное целое задаёт максимальное число батчей в группе.
- Группа — tuple[SequenceBatch, ...]; fit_batch получает группу, helper сам
  вызывает initial_state(B)/detach_state(state) у сети.
- Один backward/AdamW на групповой чанк с целевыми строками. Маска train loss —
  need_prediction; официальный WP — need_prediction & is_scored.
- Validation на точных глобальных 0/1000/2000, для этого группа может сократиться.
  Для логирования группы не дробятся. Checkpoint публикуется после validation.
- Metadata format_version=3; TrainingState format_version=2; deployment version=2.
  Чтение прежних форматов, _load_legacy_gru и save_gru удаляется.
- Состояние оптимизатора/RNG/hidden не сохраняется. Resume с прежним batch_size
  начинает следующую группу с новым AdamW, использует те же validation ID.
- Только существующие src/hft модули, Google/AAA, без новых зависимостей.
  Не менять действующий notebook/основное окружение и пользовательскую «В» в плане.

### Review Focus дополнения

1. Одинаковый F при переставленных именованных колонках должен дать ошибку — Task 7.
2. Чанк без целевых строк передаёт состояние без обновления весов — Task 8.
3. interval=1000, batch_size=32, log_every_sequences=5 сохраняют точную validation
   и группы больше пяти батчей — Task 8.
4. Прерывание на validation после укороченной группы восстанавливает cursor,
   partial window и actual optimizer_steps без повторной нулевой проверки — Tasks 8–9.
5. Преобразование F != K присутствует и в обучении, и в ONNX/submission — Tasks 7, 9.

Команды ниже выполняются в этом worktree через uv без синхронизации borrowed env.
Если uv недоступен из-за sandbox cache, использовать тот же Python напрямую
с уже имеющимся Loguru overlay; записать точную команду и причину в ledger.
Во всех прогонах PYTHONPATH=src, OMP_NUM_THREADS=1, MKL_NUM_THREADS=1;
pytest -p no:cacheprovider. Новые тесты добавлять в существующие тестовые модули.

### Task 7: Схема входа и методы recurrent-состояния

**Files:** src/hft/data/datasets.py, models/base.py, models/gru.py,
models/training.py; tests/test_datasets.py, test_sequence_selection.py,
test_gru.py, test_model_contract.py, test_training.py.

**Interfaces:**
- SequenceBatch.feature_columns: tuple[str, ...] | None = None — последнее поле,
  сохраняет прежние позиционные вызовы конструктора.
- SequenceDataset(..., feature_columns: Sequence[str] | None = None) хранит
  неизменяемый порядок, передаёт его в batch/select/sample/describe.
- PyTorchModel хранит input_size и feature_columns; validate_batch(batch)
  проверяет размер и порядок. Схема свежей модели привязывается до reset/update;
  позиционные массивы без имён проверяются по F.
- GRUNetwork(..., input_size: int | None = None) и GRUModel(input_size=None, ...)
  используют len(FEATURE_COLUMNS) по умолчанию. Для F проверять type int и F>0.
- network.initial_state(batch_size: int) -> state; network.detach_state(state)
  -> state. forward(features, state) остаётся общей точкой вычисления признаков.
- fit_recurrent_batch временно принимает один SequenceBatch как прежде,
  но без initial_state; в Task 8 его вход заменяется группой.

- [x] **RED:** добавить test_variable_feature_width, test_feature_column_order,
  test_selected_view_preserves_feature_schema, test_recurrent_state_is_carried,
  test_lstm_state_hooks. Проверить F=3/7 и несовпадение ширины; перестановку имён;
  zeros только в начале батча, равенство входящего state предыдущему выходящему,
  отсутствие grad_fn после detach. LSTM-пара проверяется тестовой сетью.
- [x] **Run RED:** uv run --no-sync pytest tests/test_datasets.py
  tests/test_sequence_selection.py tests/test_gru.py tests/test_model_contract.py
  tests/test_training.py -q -p no:cacheprovider.
  Expected: новые проверки падают на фиксированной ширине/отсутствующих hooks.
- [x] **Code:** развить указанные классы и helper; predictor.reset использует
  network.initial_state(1). Убрать tensor/tuple ветвление общего training.
  Synthetic модели и тесты привести к новому контракту без новых core-модулей.
- [x] **GREEN:** та же команда, Expected: все тесты проходят.
- [x] **Commit:** feat: support model feature schemas and recurrent state hooks.

### Task 8: Групповой TBPTT, счётчики и расписание

**Files:** models/base.py, models/gru.py, models/training.py, models/progress.py;
tests/test_training.py, test_training_progress.py, test_checkpoint_state.py,
test_training_monitoring.py, test_training_resume.py, test_model_contract.py.

**Interfaces:**
- TrainingConfig.batch_size: int = 1, positive. fit_batch(batches: tuple,
  *, optimizer, training, collect_predictions=True, epoch=0) -> BatchTrainingResult.
- BatchTrainingResult.predictions: tuple[np.ndarray, ...] | None;
  statistics — одна сумма фактических обновлений группы.
- fit_recurrent_batch(network, batches: tuple[SequenceBatch, ...], *, optimizer,
  training, collect_predictions=True, epoch=0) -> BatchTrainingResult.
- TrainingProgress.add_batch(batches, result) добавляет шаговые суммы один раз,
  метрику каждого батча отдельно. next_log_batch хранит следующий порог;
  после вывода он равен ближайшему большему кратному log_every_sequences.
- TrainingState format_version=2 хранит next_log_batch через progress;
  history.optimizer_steps — обязательный фактический накопленный счётчик.
  Убрать legacy_recurrent и вывод числа шагов из формулы GRU.

- [x] **RED:** test_grouped_recurrent_training[1,2,16,32] проверяет формы [B,C,F],
  независимый state каждого слота и updates=2 для chunk_length=10000.
  test_group_gradient_matches_mean проверяет градиенты при равных масках и
  неизменённых весах. test_warmup_chunk_carries_state проверяет отсутствие update
  на прогреве. test_group_tail_uses_actual_size проверяет последнюю малую группу.
- [x] **RED:** test_group_stops_at_validation_boundary использует дешёвую
  synthetic модель с 1001 батчем и batch_size=16/32; ровно 1000 до validation,
  последний до неё размер 8. test_group_logging_keeps_group_size проверяет
  log_every_sequences=5: вывод после 16/32, общая статистика не дублируется.
  test_group_checkpoint_resume проверяет shortened boundary, next cursor,
  best/ID/window/counters и отказ при изменённом batch_size.
- [x] **Run RED:** uv run --no-sync pytest tests/test_training.py
  tests/test_training_progress.py tests/test_checkpoint_state.py
  tests/test_training_monitoring.py tests/test_training_resume.py
  tests/test_model_contract.py -q -p no:cacheprovider.
  Expected: новые тесты падают на batch_size/одиночном fit_batch/старых counters.
- [x] **Code:** собирать группы в training.fit с ограничением до следующей
  validation и конца эпохи; коллировать очередной чанк, сохранять state по слотам.
  Обновить progress/state в соответствии с фактическими steps и порогами вывода.
  Validation/predict сохраняют публичную выдачу отдельных PredictionBatch.
- [x] **GREEN:** та же команда, Expected: все тесты проходят; сравнить прежние
  batch_size=1 cases. Удалить только legacy-проверки, противоречащие новой версии.
- [x] **Commit:** feat: train recurrent models on groups of full batches.

### Task 9: Сохранение, workflow, экспорт и документация

**Files:** models/artifacts.py, scripts/workflows.py; submission/export.py,
builder.py, runtime.py; configs/data/connectome.yaml, configs/models/base.yaml,
configs/training/default.yaml; действующие participant training defaults;
AGENTS.md, Termins.md, docs/model_workflows.md, participant README/CHANGELOG;
tests/test_artifacts.py, test_checkpoints.py, test_workflows.py, test_configuration.py,
test_export.py, test_submission.py, test_end_to_end.py.

**Interfaces:**
- metadata.yaml format_version=3 содержит input_schema={input_size: F,
  feature_columns: list[str] | None}, architecture и прежние отчёты/веса/state.
  load_model проверяет схему против построенной сети. save_model/load_model
  остаются общими, validate_best_weights получает публичное имя по PR-комментарию.
- _dataset передаёт cfg.data.feature_columns. Свежий train_from_config получает
  F до instantiate; null input_size заменяется F, явное несовпадение отклоняется.
  Загрузка использует сохранённую схему. evaluate проверяет порядок колонок.
- export_gru берёт F у модели; builder/runtime используют deployment version=2,
  input_size=F и имена, когда они доступны. Runtime проверяет F и reshape(1,1,F).
- Конфиги: data.feature_columns=null, model.input_size=null, training.batch_size=1.
  Термин группы и новые методы описать в существующих документах.

- [x] **RED:** test_feature_schema_artifact_roundtrip и grouped checkpoint
  проверяют current/best/state и два файла. test_old_artifact_is_rejected
  проверяет отсутствие metadata/версии 1/2; прежние legacy success-тесты удалить.
  test_workflow_derives_input_width проверяет null и явное противоречие.
- [x] **RED:** test_export_uses_external_input_width и
  test_submission_with_internal_feature_transform проверяют F=7, внутренний K=9,
  равенство PyTorch/ONNX и изолированный runtime. Synthetic трансформация
  регистрируется в тестах, не добавляя пользовательский индикатор в продукт.
- [x] **Run RED:** uv run --no-sync pytest tests/test_artifacts.py
  tests/test_checkpoints.py tests/test_workflows.py tests/test_configuration.py
  tests/test_export.py tests/test_submission.py tests/test_end_to_end.py
  -q -p no:cacheprovider. Expected: новый формат/ширина/export ещё не поддержаны.
- [x] **Code:** реализовать указанные интерфейсы, удалить legacy reader/alias
  и неактуальные инструкции. Удалить numeric112 из общих проверок/export;
  исходная схема соревнования в hft.utils сохраняется. Разрешить оставшиеся
  PR-комментарии только после проверки фактически сделанных исправлений;
  неоднозначные пожелания не подменять необоснованными изменениями контрактов.
- [x] **GREEN:** targeted команда выше и uv run --no-sync pytest -q
  -p no:cacheprovider. Expected: полный набор проходит. Ruff check и format
  --check только затронутых Python-файлов; git diff --check без ошибок.
- [x] **Commit/review:** один свежий независимый обзор Tasks 7–9 и затронутых
  контрактов, один проход исправления Important/Critical с RED→GREEN; записать
  результаты в существующий план, сохранить пользовательскую «В» вне индекса.
- [x] **Push:** проверить отправляемые commits/ветку и обновить тот же PR #8;
  merge не выполнять. Итог отдельно указывает, что ускорение на реальных данных
  и GPU не измерялось.


### Итог проверки дополнения от 2026-10-20

Tasks 7–9 реализованы. Полный pytest: **189 passed, 30 warnings in 426.65s**.
Предупреждения относятся к TorchScript ONNX export. Ruff check и format --check
21 затронутого Python-файла и git diff --check прошли. Проверки выполнены
на синтетических CPU-данных, без большого train/validation и GPU-измерений.

Команда полного прогона в PowerShell: PYTHONPATH=src, OMP_NUM_THREADS=1,
MKL_NUM_THREADS=1, PYTHONDONTWRITEBYTECODE=1; borrowed
../wunder-connectome/.venv/Scripts/python.exe
.superpowers/sdd/2026-10-11-gru-validation-checkpoints/run_tests.py -q --tb=short.
Runner добавлял существующий cached Loguru overlay в sys.path/PYTHONPATH
и задавал уникальный pytest basetemp внутри scratch; основное окружение
не синхронизировалось. Изолированный probe подтвердил отсутствие Loguru
в действующем окружении notebook.

Независимый read-only обзор: один Important — именованные батчи после первого
безымянного не фиксировали порядок колонок. Регрессия
`test_group_rejects_late_named_schema` воспроизвела дефект RED→GREEN;
теперь схема привязывается к первому доступному именованному train-батчу
до обработки группы. Повторный полный набор прошёл. Critical и отложенных
Minor нет. Другой сбой первого полного прогона — формат debug seq_ix для
одного батча; прежнее скалярное значение сохранено, тест clipping прошёл.

Проверены группы 1/2/16/32, граница 1000, хвосты, прогрев, непрерывность
состояния, групповой градиент, partial logging и resume. Экспортный тест
обучает сеть с внешним F=7/внутренним K=9 и проверяет изолированный submission.
В PR поле PredictionBatch.sequence сохраняется по подтверждению пользователя.

### Решения дополнения и принятые ограничения

- Ruling: reuse PowerShell/native bookkeeping on Windows, as in approved prior execution; bash scripts cannot handle drive paths — cost: bookkeeping maintained manually.
- Ruling: use borrowed Python with existing cached Loguru overlay without syncing the active environment; uv sandbox interpreter cache failed during exploration — cost: commands differ from plan, dependencies unchanged.
- Task 9 Ruling: new submission test exposed WinError 5 from hardlink publication in managed Windows filesystem; use same-directory Windows rename (probed no-overwrite) for submission/reports, retain hardlinks on POSIX — cost: Windows-specific publication path now covered by end-to-end tests.
- Task 9 Ruling: YAML validation_sample_seed inherits training.seed per PR request; explicit override keeps independent seed available — default remains 42, resume IDs immutable. User confirmed sequence stays singular. Extra schema regressions RED→GREEN: in-memory width error must not reset weights; shared predict must reject reordered names. Final review overlaps full suite, no push until both pass.
- Final Ruling: fresh AdamW/no RNG state remains approved — continuation is fine-tuning — cost: resumed trajectory differs.
- Final Ruling: remove legacy readers as explicitly requested — no old saves exist — cost: unsupported old formats require rebuilding artifacts.
- Final Ruling: no real train/GPU benchmark — correctness tests only — cost: real speed remains unmeasured.
- Final Ruling: source identity uses metadata/index and requires immutable files — approved contract — cost: same-metadata content changes may evade checks.
- Final Ruling: power-loss durability/concurrent-publication stress testing remains outside this revision — ordinary atomic publication retained — cost: OS crash durability unmeasured.
- Final Ruling: malformed current tensors/external mask coercion keep prior handling — no new demonstrated defect — cost: malformed inputs may be rejected later.
- Final Ruling: unnamed prediction inputs remain positional F-only — explicitly supported — cost: names unavailable for order verification.
- Final Ruling: fresh CLI model constructors accept input_size=F — approved new contract — cost: custom constructors must expose that argument.
- Final Ruling: direct mutation of architecture/dtype/schema fields is unsupported — constructor/load define the model — cost: callers can break invariants through mutation.
- Final Ruling: later streaming errors are checked per group without exhaustive preload — bounded-memory processing — cost: earlier updates may already have occurred.
- Final Ruling: product LSTM/export generalization/new indicators are outside scope — only opaque-state support and forward export added — cost: future architectures need adapters.
- Final Ruling: active notebook, baseline style and user plan edit stay outside changes — preserve user work — cost: separate notebook migration and baseline cleanup.


### Публикация дополнения

Код отправлен в тот же PR #8: 4a268a7 (схема/state hooks), c685ce0
(группы), 04b63c1 (артефакты/export и исправления ревью). GitHub подтвердил
новый head и 54 resolved/0 unresolved; в этой редакции закрыты 30 новых
обсуждений. Merge не выполнялся. Пользовательская «В» в исходной Task 6
остаётся только в рабочем дереве. Scratch этой задачи удаляется после
переноса записей проверки и решений в этот план; worktree сохранён для ревью PR.

### Повторные комментарии PR #8 после fe69f6c

Получено восемь новых обсуждений. Исправлены документация и термины:
общий вводный текст, num_features вместо «ширины»/F, параметры логирования,
полный термин «группа батчей», история validation_during_fit и короткий пример.
Проверены notebook-пример и два существующих теста схемы данных — 3 passed.
Продуктовый код не менялся.

Уточнение пользователя: нужны независимые списки 112/80 признаков в одном
notebook, подбор обычным Python-списком и сохранение лучших вариантов в YAML.
Существующий feature_columns аргумент SequenceDataset уже поддерживает это.
Проект нового drop_columns заменён разъяснением в существующей спецификации;
необязательное поле data.feature_columns сохраняется для CLI. Контракты и
продуктовый код не меняются. Пример расширен двумя независимыми экспериментами.
Оба новых фрагмента документации выполнены на синтетических данных: модели
с 112/80 признаками обучены, порядок 80 признаков проверен по значениям,
оба списка сохранены в YAML и прочитаны через OmegaConf.load. Предсказания
первой модели после работы со второй не изменились. git diff --check пройден.
