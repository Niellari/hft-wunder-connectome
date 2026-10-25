# Changelog

## 2026-10-25

- Восстановление публичных train/validation историй при загрузке, артефакты v4
  с AdamW/RNG и чтением предыдущего формата v3.
- Явные fresh/resume/finetune, история этапов, независимые сохранения внутри эпохи.
- Проверки конечности перед update, skip/retry_shorter, диагностика пропусков.
- Constant/linear/cosine LR по успешным updates.
- Групповая GPU validation, сравнение checkpoint, DataLoader и CUDA prefetch.
- DDP, изолированные пробы параметров и профилирование; аппаратные результаты
  записываются в [отчёт изменений](docs/training_changes.md).

### Упрощение конфигурации после ревью

- Основные YAML содержат настройки запуска; диагностика/загрузка/подбор вынесены
  в training=advanced. Добавлен справочник каждого параметра.
- Checkpoint через 1000 батчей; убран таймер сохранений.
- Validation использует device, batch_size и chunk_length обучения.
- Общий chunk_length=100 для default/gpu/ddp и отдельной evaluation;
  подбор меняет только размер группы батчей.
- Архивные настройки из прежних checkpoint нормализуются при чтении.
