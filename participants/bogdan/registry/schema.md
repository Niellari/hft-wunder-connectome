# Схема `runs.jsonl`

Каждая строка имеет уникальные `experiment_id`, `series_id`, `variant`,
`protocol_id`, `split_id`, `status`, `baseline_id`, Global WP в `scores`,
provenance исходного commit/пути, доступность артефактов и ограничения.
`t0_wp` и `t1_wp` записываются, когда восстановлены из проверенного metric
artifact; они могут быть `null`, если независимый published closure сохранил
только Global WP. `delta_global_wp`, `uncertainty`, `control`, `what_tested`,
`conclusion` и `result_status` — необязательные поля свидетельств. Отсутствие
показывается, а не выдумывается. Допустимые конечные `status` —
`completed_verified` и `superseded`; второй сохраняет завершённый
предварительный запуск, не выдавая его за выбранный результат.
