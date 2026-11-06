# Воспроизводимость и артефакты

## Исходный код

| Скрипт | Назначение |
|---|---|
| `scripts/a192_error_audit.py` | аудит ошибок, вкладов и локальных коррекций A-192 |
| `scripts/phase_behavior_study.py` | базовые фазы и листовые кластеры |
| `scripts/phase_behavior_deep_study.py` | выравнивание GRU/F2, события, пути деревьев и переходы |
| `scripts/export_phase_ml_bundle.py` | компактная выгрузка данных для самостоятельного ML-анализа |
| `scripts/boosting_potential_study.py` | scale/capacity/weighted-objective эксперименты |
| `scripts/system_atlas_study.py` | общий атлас состояний, моделей и ансамблей |
| `scripts/joint_inference_study.py` | checkpointed replay полного validation |
| `scripts/joint_inference_solution.py` | конкурсный row-wise ONNX + routed A-192 |
| `scripts/package_joint_inference_study.py` | сборка компактного архива |
| `scripts/verify_joint_inference_package.py` | независимая проверка архива |

## Защита от утечки

- На 32 dev-батчах правила выбирались на discovery-16 и проверялись на
  verification-16, но эти батчи всё равно считаются ранее использованными.
- На полном validation 1 873 батча упорядочены BLAKE2b с seed `20261105` и
  разделены 936/937.
- `is_scored` используется только в scorer и не попадает в causal router.
- Состояние не переносится между `seq_ix`; warmup — первые 99 строк батча.
- Новые основные модели в исследовании совместного инференса не обучались.

## Проверки

- Совпадение `(seq_ix, step_in_seq, is_scored)` между validation и внешней
  маской проверено на всех 37 460 000 строках.
- `need_prediction == (step_in_seq >= 99)` подтверждено.
- Replay старых A-192 и B-252 прогнозов дал `max_abs_error = 0`.
- Online F2 совпал с векторизованным F2 с `max_abs_error = 0`.
- Компактный joint-inference ZIP распакован отдельно; `verify.py` вернул PASS
  на 93 700 строках и 12 вариантах.
- Все Python-скрипты проходят `py_compile`.

## Локальные результаты

Большие данные намеренно находятся в игнорируемой папке
`participants/nikita/data/outputs/` и не должны попадать в Git. Ключевые
локальные архивы:

- `a192_error_audit_summary_only.zip` — краткий аудит без тяжёлых матриц;
- `phase_behavior_deep_study_compact.zip` — углублённые фазы;
- `phase_ml_source_bundle.zip` — до 100 МБ исходных материалов для ML;
- `boosting_potential_study_results.zip` — таблицы boosting-экспериментов;
- `system_atlas_study_compact.zip` — системный атлас;
- `joint_inference_study_compact.zip` — решение, модели и проверка полного
  validation.

Тяжёлые кэши, виртуальные окружения, worktree и веса не добавляются в Git.
Ветка хранит воспроизводящий код, компактные русские отчёты, дизайн решений и
ссылки на расположение локальных артефактов.
