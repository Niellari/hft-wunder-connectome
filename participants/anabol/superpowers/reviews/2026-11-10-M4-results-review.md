# M4 post-run review

Дата: 2026-11-10. Reviewer: `gpt-6-luna high`. Итог: **PASS**.

Проверено по M4 runner, конфигу, выполненному ноутбуку и итоговым outputs:

- Полный run завершён: 200/200 fits; входные hashes, OOF hash и metrics hash совпадают с manifest.
- OOF покрывает 3 528 273 строки; row IDs и шаги совпадают с H15 source mask; все прогнозы конечны, шаг 99 сохранён как frozen base.
- Frozen-base full WP по t0/t1/mean корректно отображён в таблице; постобработка привязана к hash сохранённого OOF и сохраняет hash runner, реально использованного при fits.
- Pooled suffix ΔWP отрицателен у всех пяти голов. MLP non-convergence и смешанные outer-fold направления раскрыты; M3 selected остаётся контекстным сравнением.
- Формулировки ограничивают claim conditional posthoc анализом на повторно использованном VALID cache; held-out/generalization выводов нет.

Ревью подтверждает корректность отчёта в заданных ограничениях, но не доказывает качество на независимых данных и не выбирает следующую модель.
