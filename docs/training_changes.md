# Изменения обучения и checkpoint

Сопоставление пунктов Roadmap с реализацией. Значения и назначение параметров: [training_parameters.md](training_parameters.md).
Использование и конфигурация:
[model_workflows.md](model_workflows.md). Термины: [Termins.md](../Termins.md).

| Пункт | Модуль и функции | Как устроено | Проверки |
|---|---|---|---|
| Восстановить validation_history при load | `models/artifacts.py`: `load_model` | Независимые копии train/validation истории доступны сразу; читаются артефакты v3/v4 | `test_checkpoints.py`, `test_artifacts.py` |
| История внутри эпохи | `models/training.py`: `fit.history_record`; `models/progress.py`: `TrainingProgress`, `TrainingStatistics` | Каждые train_history_every_batches=5 записываются фактические границы, MSE/WP от начала эпохи, LR и пропуски; вывод независим | `test_training_stages.py`, `test_training_progress.py` |
| Сохранять чаще конца эпохи | `models/training.py`: `fit.checkpoint`; `models/artifacts.py`: `save_model` | Порог 1000 батчей после группы батчей; также validation/конец эпохи; одно сохранение при совпадении | `test_training_stages.py`, `test_training_monitoring.py` |
| Дообучение с новыми параметрами | `models/training.py`: `fit`, `check_resume_compatibility`, `TrainingConfig` | finetune сохраняет веса, создаёт новый stage_id и допускает новые LR/chunk_length; resume проверяет совместимость текущего этапа | `test_training_stages.py`, `test_training_resume.py` |
| Назначение resume_state | `models/training.py`: `TrainingState`; `models/artifacts.py`: `load_model` | Позиция следующего батча и статистика этапа. Новый формат сохраняет AdamW/RNG, старый предупреждает о новом AdamW | `test_training_stages.py`, `test_checkpoint_state.py` |
| Проверки перед optimizer.step | `models/training.py`: `fit_recurrent_batch`, `_clip_grad_norm_float64_` | Неконечные output/state/loss/grad пропускают update, очищают grad и сохраняют Adam state; finite state или сброс | `test_training_stability.py`, `test_gradient_clipping.py` |
| Повтор короткими чанками | `models/training.py`: `fit_recurrent_batch`; GRU/DeepLOB: `clone_state`, `state_isfinite` | Восстанавливается hidden-before и RNG; градиенты подчанков суммируются; один update после успеха всего участка | `test_training_stability.py` |
| Режимы LR | `models/training.py`: `ScheduledAdamW` | constant/linear/cosine с фиксированным decay_updates; skip не двигает расписание; resume восстанавливает позицию | `test_learning_rate.py`, `test_training_stages.py` |
| Validation на GPU | `models/base.py`: `predict_on_device`; `evaluation/evaluator.py`: `evaluate`, `evaluate_validation` | Группы батчей, causal state, inference_mode; null наследует training device; прежний CPU predictor сохранён | `test_device_evaluation.py`, `test_evaluation.py`; CUDA parity условна |
| Сравнение промежуточных checkpoint | `evaluation/evaluator.py`: `evaluate_checkpoints`; `scripts/workflows.py`: `evaluate_from_config` | Общие ID/маски/таргеты, отдельный scope, рейтинг и путь лучшего; исходные артефакты сохраняются | `test_device_evaluation.py`, `test_workflow_performance.py` |
| Чтение и передача данных | `data/datasets.py`: `SequenceDataset.loader`; `models/training.py`: `PreparedTrainingGroup`, `iter_prepared_training_groups` | Упорядоченный DataLoader, подготовка целой группы батчей, pinned buffers, CUDA copy stream/events, bounded prefetch | `test_datasets.py`, `test_training_performance.py` |
| Профилирование | `models/training.py`: `profile_training`, `_measure_training_candidate`, `measure_distributed_candidate` | CPU/CUDA ranges чтения, подготовки, forward/backward/update и D2H; прогрев и повторы, JSON показатели и Chrome trace | `test_training_performance.py` |
| Подбор размера группы батчей | `models/training.py`: `tune_training`; `scripts/workflows.py`: `_isolated_distributed_settings` | Пробы на копиях или отдельных torchrun, OOM/NaN отклоняются, 15% запас памяти, tie 3% выбирает меньшую группу батчей | `test_training_performance.py`, Linux/CUDA пробы |
| Две GPU | `models/training.py`: `DistributedRuntime`, `_DistributedNetwork`, `fit_recurrent_batch`, `fit` | Глобальный размер группы батчей, weighted loss, dummy хвост без наблюдений, согласованный skip/retry, rank-0 writer, RNG каждого rank | `test_distributed_training.py`; Linux CI и Kaggle/NCCL |

## Проверенные результаты

Локальная среда: Windows, Python 3.13, PyTorch 2.14.1+cpu. Целевые GPU доступны
через CUDA-конфигурацию; на этой машине CUDA отсутствует.

- Проверено совпадение непрерывного CPU-запуска и stop/load/resume: текущие веса,
  AdamW, dropout RNG и позиция cosine-расписания.
- Проверено отсутствие updates и изменений Adam state при NaN/Inf; успешный
  retry_shorter делает ровно один update на исходный участок.
- GPU parity тесты пропускаются на CPU-среде. Локальный Gloo rendezvous дал
  Windows socket error 10049; ограниченный тест двух процессов включён для Linux CI.
- Ускорение одной/двух T4, CUDA overlap и выбранные оптимальные параметры
  требуют запуска на Kaggle. Числа ускорения и GPU utilization не подменяются
  результатами CPU-тестов.
- В корне уже присутствуют lint/format замечания в notebooks и utils.py;
  CI проверяет затронутые модули и тесты. Эти исходные файлы отдельно не форматируются.

## Воспроизводимая проверка Kaggle

1. Подготовить CUDA-окружение с тем же ядром и реальными train/validation файлами.
2. Запустить `training=gpu training.profiling.enabled=true` и указать
   `training.profiling.trace_dir=outputs/profile-single`. Сохранить строки/сек,
   время этапов, память и validation WP.
3. Повторить с выключенным prefetch и теми же batch_size/chunk_length/seed.
4. Запустить две T4 через torchrun с `training=ddp`; сначала сравнить одинаковую
   глобальную группу батчей и chunk_length, затем включить tuning.enabled=true.
5. Проверить все CUDA parity тесты, NCCL skip/retry на одном плохом rank,
   неполный хвост и stop/load/resume. Опубликовать фактический отчёт измерений
   перед закрытием аппаратного пункта Roadmap.

## Решения при ревью

- Для старых recurrent-рецептов сохранена совместимость с tensor/tuple state;
  новые архитектуры используют собственные clone_state/state_isfinite.
- stage_id выбирается с учётом незавершённого этапа, всех историй и provenance.
- DDP timeout вынесен в distributed_timeout_seconds=3600: полная validation
  может занимать больше двух минут. Для более долгой оценки задаётся явный бюджет.
- История не хранит фиктивные промежуточные веса: точка сохранения всегда
  соответствует завершённой группе батчей.
