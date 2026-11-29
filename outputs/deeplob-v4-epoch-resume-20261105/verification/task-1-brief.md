 Versioned optimizer/RNG payload and persistence

**Files:** Modify `src/hft/models/training.py`, `src/hft/models/artifacts.py`, `src/hft/models/base.py`; test `tests/test_checkpoint_state.py`, `tests/test_checkpoints.py`.

**Interfaces:**
- TrainingState принимает только пары `(2, "fresh_optimizer")` и `(3, "restore_optimizer")`; для второй требуется граница завершённой эпохи (`next_epoch >= 2`, `next_batch_index == 0`). Остальные поля и проверки остаются прежними.
- Приватные функции в training.py: `_capture_resume_payload(network: nn.Module, optimizer: torch.optim.Optimizer, device: torch.device) -> dict`, `_validate_resume_payload(payload: Mapping, network: nn.Module) -> dict`, `_restore_resume_payload(payload: Mapping, network: nn.Module, optimizer: torch.optim.Optimizer, device: torch.device) -> None`.
- Payload содержит `optimizer`, `rng`, `parameter_names`, `device`. optimizer — state_dict AdamW; parameter_names — упорядоченный список имён network.named_parameters(). device фиксирует тип, индекс и число CUDA-устройств при сохранении. rng содержит Python random, NumPy legacy RNG, torch CPU и CUDA states при CUDA-обучении. Кодировать NumPy-состояние простыми структурами, без pickled NumPy objects; тензоры сохранять CPU-копиями.
- `save_model(..., resume_payload: Mapping | None = None)` публикует format 4 только для restore_optimizer; loader поддерживает 3/4 и проверяет соответствие format/state/payload. PyTorchModel хранит `_resume_payload = None` до загрузки; существующий `_save_checkpoint(..., **reports)` передаёт payload.

- [ ] Написать `test_epoch_state_roundtrip` / `test_epoch_state_rejects_mid_epoch_cursor`: новый state round-trip; сочетания версий/режимов и cursor вне границы эпохи вызывают ValueError. Старый make_state остаётся format 2.
- [ ] Написать `test_optimizer_rng_payload_roundtrip`: выполнить реальный AdamW step, сохранить payload в checkpoint, torch.load(weights_only=True); сравнить moments, step, имена, current/best и следующие random/NumPy/torch draws после восстановления; assert ровно два файла.
- [ ] Написать параметризованный `test_epoch_payload_rejects_corruption`: отсутствует optimizer/RNG, перемешаны имена, неверная форма moments, отрицательный/nonfinite step, NaN/Inf moments или невалидный RNG → ValueError. Отдельно разрешить отсутствие state у параметра, который не получил градиент.
- [ ] Написать `test_epoch_payload_is_independent_snapshot` и расширить atomic-write test: последующие optimizer.step/RNG draws не меняют уже захваченный payload; сбой torch.save не меняет прежний checkpoint.
- [ ] Запустить через uv `pytest tests/test_checkpoint_state.py tests/test_checkpoints.py -q`; подтвердить RED на новых требованиях, без ошибок подготовки тестов.
- [ ] Реализовать указанные интерфейсы в существующих модулях. Валидация сверяет param_groups, отображение параметров, допустимые AdamW state keys, формы и конечность значений, RNG-структуры на локальных генераторах без изменения глобального RNG. Пустое state неиспользуемого параметра разрешено; пропуски обязательного payload нового формата запрещены.
- [ ] Восстанавливать optimizer через load_state_dict с правилами AdamW для step и моментов; глобальный RNG менять только при вызове restore из fit. При несовместимых CUDA-устройствах восстановить применимую часть и предупредить. CPU-only загрузка не инициализирует CUDA.
- [ ] Запустить через uv `pytest tests/test_checkpoint_state.py tests/test_checkpoints.py tests/test_artifacts.py -q`; получить GREEN, включая прежние format-3 round-trip и ошибку неподдерживаемого format 2 артефакта.

