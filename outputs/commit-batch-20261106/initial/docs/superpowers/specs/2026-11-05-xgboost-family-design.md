# Семейство бустингов: XGBoost A-192

## Цель и согласованные решения

Добавить в AK_research полноценное семейство бустингов рядом с GRU и DeepLOB: конфиги, train/validate/evaluate, сохранение/загрузка, реестр и CPU submission. Первая реализация — XGBoost A-192; CatBoost и LightGBM подключаются позднее.

Пользователь согласовал:

- Работу через Superpowers, начиная с brainstorming.
- Конкретную первую реализацию XGBoost, без универсального движка нескольких библиотек.
- Отдельный training-пресет при общей команде train.
- CPU и CUDA с явным выбором; CUDA по умолчанию, без скрытого fallback.
- Первый проверочный запуск: 512 train-батчей × 1024 post-warmup строки, оба ограничения доступны в конфиге.
- Новый модуль src/hft/models/boosting.py для модели, настроек обучения, A-192 и predictor.
- Сначала добавить код и маленькие тестовые модели; submission проверить в ходе реализации; реальное обучение 512×1024 выполнить после проверок.

Остальные конкретные имена, значения и ограничения ниже — инженерные предложения автора дизайна, передаваемые на одобрение вместе с этим документом.

## Рассмотренные подходы

1. Перенести исследовательскую ветку целиком: отклонено из-за другого цикла обучения, зависимостей и структуры общего ядра.
2. Универсальный BoostingModel с тремя движками сразу: отложено. Различия обучения, артефактов и экспорта ещё не проверены.
3. Перенести проверенный математический набор и XGBoost, адаптировав их к существующему BaseModel: выбран пользователем. Общие обязанности остаются в существующих модулях.

Для deployment предлагается нативное обучение и ONNX-инференс: наличие XGBoost в scorer не подтверждено, а ONNX Runtime указан в starterpack. Возможность корректного экспорта vector-leaf деревьев должна быть доказана небольшими тестами в реализации. Не подменять модель двумя независимо обученными регрессиями при проблемах экспорта.

## Распределение ответственности: PROCESS-03

| Модуль | Изменение |
|---|---|
| models/base.py | Только необходимое уточнение типа настроек fit; BaseModel остаётся независимым от PyTorch-цикла, текущие сигнатуры сохраняются. |
| models/boosting.py, новый, размещение согласовано | XGBoostModel, XGBoostPredictor, BoostingTrainingConfig, самодостаточный NumPy A192FeatureState, подготовка матриц и нативный fit. |
| models/training.py | Существующий PyTorch-цикл не переиспользуется для деревьев и не копируется в новый fit. |
| data/datasets.py | Существующие SequenceDataset, sample/select/iter_from, проверки батчей; новая логика индексации не нужна. |
| models/artifacts.py | Общие публикация/загрузка, атомарность, schema validation и реестр; формат бустинга добавляется здесь. |
| evaluation/evaluator.py | Прежний evaluate/GlobalAccumulator; PyTorch evaluate_validation не превращается в цикл обучения бустинга. |
| scripts/workflows.py | Создание модели и соответствующего training config, общий запуск и отчёты. |
| submission/export.py, builder.py, runtime.py, check_runtime.py | Экспорт деревьев, автономный код признаков, ZIP и проверка нового deployment. |
| configs/models/boosting/base.yaml и v1.yaml | База семейства и первая версия с точной A-192 схемой. |
| configs/training/boosting.yaml | Параметры обучения бустинга. |

Проверены base.py, training.py, artifacts.py, datasets.py и Torch _CausalFeatureBranch в deeplob.py. Последний включает nn.Module/MLP и не подходит для автономного NumPy-инференса бустинга. Его реализация и веса не меняются. Отдельный пакет features и новые core-модули сверх согласованного boosting.py не требуются.

## Модель и конфиги

XGBoostModel наследует BaseModel, а не PyTorchModel. model_kind='boosting', engine='xgboost'; это согласует presets models/boosting/v1 и текущую проверку family==kind в реестре. Класс экспортируется из models/__init__.py. XGBoost импортируется лениво: существующий GRU/DeepLOB импорт не должен инициализировать CUDA/XGBoost.

Внешний вход всегда канонические 112 полей FEATURE_COLUMNS в исходном порядке; внутренний вход деревьев — 192. Вход другого размера/порядка отклоняется. Два выхода строго [t0,t1], float32, конечные.

Модель фиксирует gbtree, hist, multi_strategy=multi_output_tree, reg:squarederror, max_bin=256. Параметры структуры берутся из проверенного run_core_retraining.py: max_depth=5, min_child_weight=19.74076879748695, subsample=0.887847801371473, colsample_bytree=0.6003939968101376, reg_lambda=0.1755360591963206, reg_alpha=0.13997797105735274, gamma=2.728581516007416. Число раундов, learning_rate и устройство относятся к training.

```yaml
# training/boosting.yaml
rounds: 300
learning_rate: 0.05099941750366501
device: cuda
seed: 42
threads: 4
max_train_batches: 512
rows_per_batch: 1024
early_stopping_rounds: null
validation_sample_batches: 32
validation_sample_seed: 42
log_every_rounds: 10
```

rounds — верхний предел числа новых boosting rounds одного fit, не эпохи и не число деревьев на таргет. В первой реализации fit всегда fresh; обучение от загруженного артефакта явно отклоняется, чтобы не выдать сброс модели за продолжение. Нативное продолжение и периодические round-checkpoint — отдельное последующее расширение, не перенос AdamW/RNG протокола GRU. checkpoint_dir, если задан, получает один финальный checkpoint формата бустинга; существующие каталоги не перезаписываются. Это сознательное ограничение первой версии, требующее одобрения дизайна.

Положительные целые и seed валидируются без bool/float/string; max_train_batches=null означает все доступные train-батчи. rows_per_batch=null означает все need_prediction строки; положительное значение <=19901. device допускает cpu/cuda/cuda:N. Недоступная CUDA, несовместимая сборка или OOM завершают запуск с сообщением, без смены устройства/выборки/алгоритма.

Workflow выбирает BoostingTrainingConfig для XGBoostModel и прежний TrainingConfig для PyTorch. Существующие внешние BaseModel потребители сохраняют прежний путь; лишние и неподходящие параметры training отклоняются. DeepLOB feature_compile override сохраняется только для DeepLOB. Валидация по окончании fit использует существующий evaluator, а не PyTorch epoch machinery.

Пример композиции: training=boosting, '~models/gru@model', '+models/boosting@model=v1'. База семейства наследует models/base в том же package, v1 наследует базу; эпохи/AdamW параметры в boosting-пресете отсутствуют. paths и меняемые параметры не зашиваются в Python.

## Точная A-192 и причинность

Источник: origin/docs/a192-feature-ab36-results-20261103, commit 0ac82e2ef4da148f8a8f7f9c2661e4f038e0cf9d, experiments/f2-core-selection-192/ordered_columns.json. Математика: origin/codex/boosting-optuna-search, commit 3265122701903e2733d9b67f3c995ac90cc499d5, training/catboost_micro.py и multioutput retraining.

Порядок переносится дословно в v1.yaml, а не реконструируется по importance: 98 raw +31 p_ema +51 vt_ema +12 vt_delta. SHA256 JSON списка с separators=(',',':'), UTF-8: 8b05e802a50e0db1148dddcd1e0d5d42a3e669250635278fcb301c87743d3d2c. Этот хеш отличается от архивного source_candidate_sha256, что ожидаемо.

A192FeatureState содержит только NumPy-логику и конечную историю, независимую от estimator. Для raw возвращается текущий элемент; vt_delta_h — x[t]-x[t-h] с нулём при недостаточной истории; EMA применяется к последовательности изменений x[t]-x[t-1], d[0]=0, alpha=2/(span+1), начальное состояние ноль. Горизонты и порядок задаёт frozen schema. Обновляются все события, включая warmup, до проверки need_prediction. На новом seq состояние сбрасывается.

Пакетный transform использует тот же порядок float32 вычислений, что update одного события; тестируется точное совпадение batch/chunk/step и причинность при изменении будущего. Не нужно материализовать полный F2-660. История рассчитывается по полному батчу до отбора train/monitor строк. Самодостаточный класс будет включён builder в solution.py из одного исходника; копировать алгоритм вручную в runtime.py нельзя.

## Обучающие данные и память

SequenceDataset.sample ограничивает только train-источник: фиксированный seed, выбор без повторов, исходный порядок после выбора. Для generic re-iterable источника используются IDs с тем же правилом выбора; one-shot iterator отклоняется до fit. max_train_batches больше доступного количества означает использовать все доступные, фактическое число записать.

Из каждого выбранного полного батча берутся rows_per_batch равномерно распределённых уникальных post-warmup позиций: np.linspace(99,19999,n,dtype=int64), либо все need_prediction позиции при null. Ни target, ни validation mask не участвуют в выборе train строк. В metadata сохраняются источник/его fingerprint, выбранные IDs, правило/позиции строк и фактические количества. train и val IDs не должны пересекаться; при пересечении ошибка.

X имеет float32 [524288,192] — 384 MiB для согласованного запуска; y — [524288,2]. Размеры рассчитываются до выделения, память ограничивается выбранной матрицей плюс один полный батч и нативные буферы. Используется QuantileDMatrix, для CUDA без дублирования всей исходной матрицы на GPU вручную; фактический пик измеряется. Большие overrides не обещают вместимость и не включают автоматический external-memory режим.

## Early stopping, прогресс и итоговая оценка

По умолчанию early_stopping_rounds=null: 300 раундов соответствуют стартовой исследовательской постановке, без неявного подбора best iteration. Исторические 0.408 нельзя обещать: текущий split и обучение могут отличаться.

При явно включённом early stopping требуется val_data с официальной is_scored маской. Выбираются до validation_sample_batches полных независимых val-батчей с фиксированным seed, история считается целиком, в мониторную матрицу попадают только need_prediction & is_scored строки. Для неё задаётся QuantileDMatrix(ref=train_matrix). Мониторная WP — глобальная корреляция по двум выходам с тем же clipping/весами, не среднее по батчам; используется существующая weighted_pearson по объединённым выбранным строкам, сверенная с GlobalAccumulator. Максимизируется WP; stopping относится только к этой фиксированной выборке. При нуле scored rows ошибка. Если stopping отключён, мониторная матрица не создаётся.

Лог по round содержит номер, время и training RMSE, а при мониторинге WP и best round. Финальный val_data всегда проходит потоковый evaluate по всем батчам, разрешённым data.max_sequences. Не строить 37-миллионную A-192 validation-матрицу в RAM; predict обрабатывает по одному полному батчу, CPU booster snapshot и векторный native prediction. Официальный итоговый WP пишется в прежнем формате evaluator с scope и фактическими IDs/лимитами; мониторный WP маркируется отдельно.

При stopping сохраняется полный booster и best_round (1-based число полезных раундов), inference/экспорт используют ровно этот префикс. Без stopping best_round равен фактически завершённым rounds. CPU/CUDA не обязаны давать одинаковые деревья или побитовое качество; измеряются результат и воспроизводимость каждого пути отдельно.

## Артефакты и реестр

Общий save_model/load_model получает dispatch по виду модели/metadata.kind. PyTorch registry, format_version 3/4 и веса weights.pt остаются на прежнем пути. Бустинг использует format_version=5, kind=boosting, engine=xgboost, файлы metadata.yaml и weights.json (native XGBoost JSON). Сохранение — атомарная публикация нового/пустого каталога, без pickle и перезаписи существующих результатов.

Единственный metadata словарь содержит external schema 112, ordered internal schema 192/hash, параметры, resolved_config, training selection/fingerprint, trained_rounds/best_round, eval history, время и итоговый validation report; никаких отдельных feature/params/history manifests одной модели. Нативный booster при загрузке настраивается для CPU-инференса; training.device из metadata не запускает CUDA автоматически. save/load проверяет типы, конечность чисел, schema hash, target count, feature width и совместимость native JSON. Неподдерживаемый engine/format отклоняется.

Реестр расширяется для artifact_type=xgboost, берёт имя файла из проверенного формата, хеширует оба файла и проверяет загруженную модель соответствующим валидатором вместо обязательного network.state_dict. Семейство metadata.kind=boosting соответствует model_ref=models/boosting/v1. Старые записи и submission-only записи читаются без миграции. Для training summary достаточно существующих batches/rows/dataset/note; rounds можно записывать в note, не выдавать их за epochs. Сам реестр обученными тестовыми моделями не пополняется автоматически.

## Submission и экспорт

Сохраняется ZIP из solution.py, model.onnx, deployment.json, лимит 20 000 000 bytes и 1 CPU thread. Новая deployment format_version=5, kind=boosting, engine=xgboost_onnx; метаданные содержат внешнюю 112-схему и ordered A-192/hash. ONNX принимает float32 [N,192] и выдаёт [N,2]. История A-192 хранится в NumPy runtime, граф деревьев stateless.

В existing export.py реализовать ограниченный проверяемый перевод native JSON numerical vector-leaf gbtree в ai.onnx.ml TreeEnsembleRegressor, с n_targets=2, без нового converter dependency. Переносить общие split, оба leaf weights, base_score, строгое сравнение порогов, default/missing routes и только выбранный best_round префикс. Значения shrinkage читать в соответствии с pinned JSON, не умножать learning_rate повторно по предположению. Categorical/DART/другие objectives и неизвестные JSON layout отклонять.

Корректность этого пути ещё не доказана. Обязательный ранний тест реализации — маленький двухвыходной estimator, CPU и CUDA, нативное save/load, экспорт и ORT. Если экспорт не проходит, работу над поддержкой submission не объявлять завершённой, не заменять estimator автоматически; собрать факты и согласовать изменение дизайна.

Runtime использует только Python stdlib, NumPy и ONNX Runtime. Builder включает точный исходник самодостаточного A192FeatureState в solution.py; импортов hft, xgboost и torch там нет. Callback обновляет историю на каждом событии, возвращает None при warmup, сбрасывает историю при смене seq, иначе два конечных float32. Один и тот же генератор используется в local predictor и ZIP.

Изолированный check_runtime расширяется для проверки полного батча, длинного горизонта EMA, смены seq и повторяемости; текущие быстрые проверки GRU/DeepLOB не замедлять. Сравнить native batch, native streaming и ZIP CPU на реальных событиях и маленьких моделях с пороговыми/константными примерами. Допуск native↔ONNX atol=1e-5, rtol=1e-4; near-threshold расхождения маршрута отдельно исследуются, не скрываются средним loss. Compatibility test использует ORT 1.23.2 из starterpack.

## Зависимости и окружение

Через uv добавить xgboost>=3.4.1,<3.5 и обновить uv.lock вместе. Выбор конкретного wheel/варианта CUDA проверяется на Python 3.11 и текущем драйвере 615.71.09; PyTorch cu126 сам по себе не доказывает совместимость XGBoost. Общие зависимости Torch и ONNX не обновлять без необходимости. Не устанавливать пакеты/не менять окружение на стадии дизайна.

CPU tests обязательны в обычном окружении; CUDA tests требуют GPU и маркируются skip только при его реальном отсутствии. Ошибку поддерживаемой CUDA-конфигурации нельзя объявлять успешным CPU fallback. Для небольших обучений тестов backend override CPU; отдельные CUDA tests подтверждают именно GPU updater/device, а не только отсутствие исключения.

## Приёмка и порядок реализации

1. Тесты AAA/TDD для A-192 схемы, причинности, step/chunk/batch, warmup/reset и входных ошибок.
2. Маленькие CPU/CUDA fit-модели, shape [N,2], явный backend, корректные типы training и отсутствие Torch-specific параметров.
3. save/load и финальный checkpoint, проверка конечности/повреждений/схемы; прежние PyTorch артефакты и resume проходят регрессии.
4. Общие train/validate/evaluate конфигом, bounded train sampling, early stopping off/on, потоковый официальный WP, совместимость реестра.
5. Проверяемый ONNX export и изолированный ZIP с ORT 1.23.2; реальные данные, full-batch reset, native/ZIP parity и CPU throughput/RAM/size.
6. Полный CPU suite и релевантные CUDA tests, Ruff/format/diff, независимый review фактического incremental diff, документация.
7. Только после прохождения реализации — отдельный первый реальный запуск 512×1024 на CUDA и полноценная оценка. Длительное обучение не включается скрыто в тесты; тестовые веса не называются обученным боевым решением.

Запусков скрытой проверяющей системы, push/merge и автоматических commit нет. Существующие незакоммиченные изменения feature_compile/deferred reporting/реестра и параллельные планы сохраняются. Будущий план реализации должен опираться на снимок до изменений и проверять только свой incremental diff.

## Условия одобрения

Документ фиксирует полное семейство до submission, но первую реализацию ограничивает XGBoost A-192 и fresh fit без продолжения существующего booster. Все остальные train/val/eval/save/load/registry/build-submission возможности входят в первую поставку. Факт поддержки ONNX/GPU устанавливается тестами, не этим документом. После одобрения дизайна следующий этап — writing-plans; затем реализация по согласованному плану.

## Согласованное уточнение окружения

XGBoost 3.4.1 требует Python >=3.12. Пользователь согласовал отдельное Python 3.12 окружение для нативных CPU/CUDA операций XGBoost; основной проект и автономный ONNX submission сохраняют Python 3.11. Зависимость xgboost>=3.4.1,<3.5 добавляется с python_version>=3.12 marker. NumPy feature/config tests и прежние модели проверяются на 3.11, нативный бустинг — на 3.12; 3.11 при попытке native fit/load даёт явную ошибку окружения.
