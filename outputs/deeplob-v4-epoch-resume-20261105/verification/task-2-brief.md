 Epoch-end capture and continuation in the shared fit

**Files:** Modify `src/hft/models/training.py`; test `tests/test_training_resume.py`, `tests/test_training_monitoring.py`, `tests/test_deeplob_training.py`.

**Interfaces:**
- Существующий `fit_model` использует Task 1 helpers. Closure checkpoint получает приватный keyword `restore_optimizer: bool = False`; epoch-end вызов передаёт True, initial/mini вызовы остаются False.
- Resume payload восстанавливается после создания сети/AdamW, выбора validation sample и progress setup, до training loop. Только новый format 4 восстанавливает AdamW; legacy resume выдаёт одно понятное предупреждение и сохраняет прежний fresh-optimizer путь.
- Приватный `_resume_payload` очищается вместе с другими использованными resume-полями после успешного восстановления. Отказ в проверках происходит до optimizer.step.

- [ ] Написать `test_epoch_resume_matches_uninterrupted_adamw`: реальные одинаковые данные, seed, chunk/group settings; сравнить непрерывные 2 эпохи и 1 эпоху → load epoch checkpoint → epochs=2. Проверить последние checkpoint weights и optimizer state с rtol=0/atol=0 на CPU, best weights, counters/selected epoch и численные поля истории; исключить времена и пути.
- [ ] Написать `test_epoch_resume_restores_random_operations`: тестовая PyTorchModel в том же test-модуле использует dropout и Python/NumPy randomness в batch recipe, predictor constructor расходует RNG. Оба сценария стартуют с одинаковыми RNG; после загрузки намеренно сделать посторонние draws. Сравнение последних весов и следующих draws должно быть точным после продолжения. Использовать локальные fixtures и существующий контракт fit_batch, без нового core-модуля.
- [ ] Написать `test_epoch_resume_keeps_previous_best`: худшая вторая эпоха оставляет best первой, при этом optimizer связан с current второй. Проверить итоговый inference artifact не содержит resume payload и сохраняет format 3.
- [ ] Расширить legacy/intermediate resume tests: mini checkpoint остаётся fresh_optimizer и выдаёт предупреждение; старый epoch-end format 3 так же читается; epoch-end нового цикла получает format 4. Подтвердить, что обычный inference load→fit по-прежнему начинает fresh fit.
- [ ] Написать `test_invalid_epoch_payload_prevents_updates`: spy optimizer.step и несовместимые данные/config или повреждённый payload; assert step не вызван. Сохранить проверки нового checkpoint_dir, неизменного batch_size и общего epochs.
- [ ] Запустить через uv `pytest tests/test_training_resume.py tests/test_training_monitoring.py -q`; наблюдать содержательный RED новых сценариев.
- [ ] Подключить capture после epoch validation / выбора best и до сериализации checkpoint; сохранить текущие веса до финального возврата best в сеть. Подключить restore без повторной инициализации network и без отдельного цикла обучения. Обновить только затронутые существующие assertions о версии epoch checkpoints.
- [ ] Запустить через uv `pytest tests/test_training_resume.py tests/test_training_monitoring.py tests/test_checkpoints.py tests/test_deeplob_training.py -q`; получить GREEN.

