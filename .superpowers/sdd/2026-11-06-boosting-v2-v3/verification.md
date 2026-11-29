# Проверка интеграции XGBoost v2/v3

Проверочное обучение: 1 train-батч, 64 строки, 3 раунда на CUDA. Эти веса не являются результатом полноценного обучения или оценки качества.

| Версия | Callback events/s | Peak RAM MiB | ZIP bytes | Max abs prediction error |
|---|---:|---:|---:|---:|
| v2 | 1324.3 | 78.1 | 14972 | 1.49e-08 |
| v3 | 4996.7 | 77.3 | 17648 | 1.49e-08 |

Среда runtime: Python3.11/ORT1.23.2, один CPU thread; 40000 реальных событий с reset между батчами. Native↔ZIP allclose atol1e-5/rtol1e-4. Сборщик дополнительно проверил80000 синтетических callbacks. Замеры локальные при параллельном выполнении тестов; hidden-test runtime не подтверждён. RAM измерена по /proc/self/status VmHWM.

Ревью: LEAD float32-before-argmax и учёт калибровки в fit_seconds исправлены с RED→GREEN. Добавлен интеграционный тест изменённого validation/excluded train/calibration limit и fresh fit. Итог: native 82 passed (352.98s), основной pytest 469 passed / 43 skipped (491.48s); Ruff check/format и git diff --check прошли. Полные логи сохранены рядом.

Отложенное Minor: отдельный тест constant_and_window_boundaries проверяет конечность и длину истории, а не каждый внутренний буфер после20000 шагов. Математика отдельно проверена независимым reference на полном реальном батче, runtime — на повторных полных батчах.

## Принятые решения

- Ruling: keep AK_research in place — explicit user preference and approved design — existing changes require baseline-relative review.
- Ruling: skill shell helpers lack execute bit — equivalent task briefs and evidence recorded here without modifying skill permissions.
- Ruling: do not commit mixed initial XGBoost changes — baseline files copied for incremental review — work remains local.
- Ruling: new-recipe isolated build check budget 180s; legacy check remains 60s — bounded allowance for 80k feature callbacks, not a hidden-test runtime claim — costs up to 120s extra on a stalled check.
- Final: Ruling: pre-existing XGBoost/DeepLOB/dashboard diff remains outside incremental review — preserve initial work — defects in unrelated initial changes are not attributed to this task.
- Final: Ruling: long-training quality remains a subsequent experiment — approved scope — smoke3round/64row artifacts must not be used as evaluated models.
- Final: Ruling: hidden-test performance remains unverified — only local callback/RAM measurements available — hidden runtime may exceed budget.
- Final: Ruling: reviewer pending native/v3 smoke now closed by77passed native rerun and both real ORT1.23.2 smokes; final rerun still required after review fixes — no completion claim until green.

Исходные изменения сохранены, коммиты не создавались; рабочая папка навыка оставлена с baseline и incremental diff для последующей проверки. Сценарии неисполняемых shell-скриптов навыка выполнены эквивалентно без изменения прав самих навыков.
