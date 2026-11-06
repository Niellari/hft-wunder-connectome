# Configurable Training Loss Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans or superpowers:subagent-driven-development to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Выбор MSE / weighted MSE через `training.loss.name`, default `weighted_mse`.

**Architecture:** Развивать существующие `models/training.py` и `models/progress.py`.
Существующие artifacts сохраняют конфигурацию и историю; legacy checkpoint
сохраняют семантику MSE. Новые core-модули не создавать.

**Tech Stack:** Python, PyTorch, Hydra/OmegaConf, pytest, uv, ruff.

**Spec:** `docs/superpowers/specs/2026-11-05-configurable-training-loss-design.md`.

## Global Constraints

- Default `weighted_mse`; альтернативное имя `mse`; версия v6 не создаётся.
- Формула weighted MSE совпадает с экспериментом, epsilon `1e-8`.
- `training_mse` остаётся обычным MSE; официальный WP не меняется.
- Старые checkpoint без loss означают MSE; смена loss при resume запрещена.
- Metadata + weights: существующий формат хранения без дополнительных файлов.
- Ветка `AK_research`; сохранять исходные unstaged изменения. Новые зависимости,
  commit, push и длительное обучение в эту задачу не входят.

## Review Focus

1. Нулевые веса одного/обоих таргетов: конечный loss и градиенты (task 1).
2. Неверная вложенная конфигурация: понятная ошибка до изменения весов (task 1).
3. Обрезание влияет только на веса: большие residual остаются исходными (task 1).
4. Legacy resume: отсутствующий loss не превращается в weighted MSE (task 2).
5. Deferred reporting и выключенный вывод: сохраняется настоящий MSE (task 2).

## Task 1: Вычисление и выбор loss

**Files:** modify `src/hft/models/training.py`,
`src/hft/configs/training/default.yaml`; create `tests/test_training_losses.py`;
modify `tests/test_configuration.py`.

**Interfaces:** `TrainingConfig(loss={"name": "mse"})` и
`TrainingConfig.from_config(cfg.training)` дают нормализованный словарь;
default `{"name": "weighted_mse"}`.
Приватная `_compute_training_losses(predictions, targets, *, name: str)`
возвращает `(objective, ordinary_mse)` как скалярные Tensor.

- [ ] Написать AAA-тесты выбора default/override в Python и Hydra;
  ошибочных имён, bool/null/строки вместо mapping, лишних ключей.
- [ ] Добавить числовые тесты: p=0 и y=[1,2] в каждом таргете дают
  weighted MSE=3, MSE=2.5; y=[1,4] дают weighted MSE=11, MSE=8.5.
  Добавить равные веса, нулевые веса, конечные gradients и независимость голов.
- [ ] Запустить новые тесты через uv; подтвердить ожидаемые FAIL.
- [ ] Реализовать конфигурацию и helper в существующем training.py;
  добавить default в общий YAML. Проверить новые тесты (PASS).

## Task 2: Общий цикл, статистика и старые checkpoint

**Files:** modify `src/hft/models/training.py`, `src/hft/models/progress.py`,
при необходимости `src/hft/models/artifacts.py`;
tests: `tests/test_training_losses.py`, `tests/test_training.py`,
`tests/test_training_progress.py`, `tests/test_training_resume.py`,
`tests/test_checkpoint_state.py`, `tests/test_artifacts.py`;
docs: `README.md`, `CHANGELOG.md`, `docs/model_workflows.md`.

**Interfaces:** общий recipe использует helper task 1;
`TrainingStatistics.mse_total` хранит сумму MSE по элементам;
`TrainingStatistics.add_step(..., *, mse: float | None = None)` сохраняет
совместимость старых вызовов (None означает mse=loss).
`EpochRecord.training_loss: float | None = None` добавляется после существующих
полей, `training_mse` не меняет смысла. Сериализация новых записей включает loss.

- [ ] Написать и запустить падающие интеграционные тесты: разные loss дают
  ожидаемо разные обновления одной и той же сети; GRU/DeepLOB учитывают настройку;
  warm-up не влияет; `training_mse` равен реальному MSE предсказаний до обновления,
  `training_loss` равен выбранному objective при включённом/выключенном выводе.
- [ ] Написать и запустить падающие тесты статистики: round trip нового
  `mse_total`, восстановление legacy из `loss_total`, CPU/CUDA и deferred reporting.
- [ ] Написать и запустить падающие тесты checkpoint: старый artifact читается;
  старый checkpoint без loss продолжается с явным mse; weighted_mse отклоняется
  до обновления; новый weighted checkpoint точно продолжается с тем же loss;
  параметры loss сохраняются в metadata. Использовать существующие fixtures.
- [ ] Подключить helper к общему recipe; обновить накопление/слияние статистики,
  историю эпох и legacy-нормализацию при чтении и проверке resume. Не менять
  inference или официальный evaluator; не переписывать существующие артефакты.
- [ ] Обновить прежние тесты, проверявшие именно MSE-обновление: явно выбрать
  mse, сохранив отдельные проверки нового default. Получить PASS новых тестов.
- [ ] Описать default, `training.loss.name=mse` и legacy resume в общей
  документации; добавить изменение в CHANGELOG без истории эксперимента в API.
- [ ] Выполнить `uv run pytest`, `uv run ruff check .` и
  `uv run ruff format --check .`; перечислить любые исходные ошибки отдельно.
  Проверить итоговый diff относительно исходных изменений, без commit/push.

## Self-review

Оба варианта loss, новый default, корректная история, наследование GPU-пресетом,
старые артефакты и обе ветки resume покрыты задачами. Формула, интерфейсы и
размещение согласованы между spec и планом. Вопрос выбора архитектуры модели
закрыт: изменений сети и новой версии нет.
