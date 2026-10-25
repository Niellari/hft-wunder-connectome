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
