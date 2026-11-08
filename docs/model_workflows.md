# Обучение, оценка и submission

## DeepLOB

### Компиляция дополнительных признаков

`model.feature_compile` задаёт способ расчёта дополнительных признаков при
обучении на CUDA. Семейный конфиг DeepLOB по умолчанию использует `compile`.

| Значение | Выполнение |
|---|---|
| `"off"` | Обычный векторизованный расчёт |
| `compile` | `torch.compile` в стандартном режиме |
| `compile_cuda_graphs` | `torch.compile` с `reduce-overhead` и CUDA Graphs, где поддерживаются |

Компилируется полный чанк полной группы батчей, заданных `training.chunk_length`
и `training.batch_size`. Короткие чанки, неполные группы батчей, CPU, validation,
prediction и ONNX используют обычный расчёт. У версий без дополнительных признаков
эта настройка не запускает компилятор. Первый подходящий чанк включает подготовку
компиляции; ускорение зависит от устройства и доли расчёта признаков в обучении.
В логах `requested` показывает выбранный режим, `effective` — фактический.

```yaml
model:
  feature_compile: compile
```

При загрузке сохраняется режим из `resolved_config.runtime.feature_compile`.
Артефакты без этой настройки используют `"off"`. Режим можно изменить перед
продолжением через `loaded.feature_compile = "compile"`, сохранив веса и AdamW.
Для workflow с загрузчиком доступны такие overrides:

```sh
uv run python -m hft.scripts.train.train \
  '~models/gru@model' \
  '+model={_target_:hft.models.load_model,path:outputs/run/checkpoints/batch-0000000001,feature_compile:compile}' \
  training.epochs=2 outputs.artifact=outputs/continued/artifact \
  outputs.checkpoints=outputs/continued/checkpoints
```

Настройки данных и обучения при продолжении должны соответствовать исходному
запуску; `training.epochs` задаёт общее число эпох. Изменение режима компиляции
допускается, но побитовое совпадение дальнейшего обучения между режимами
не гарантируется. Ошибка подготовки или выполнения компиляции выводит
предупреждение и отключает её до следующего `fit`; обновления оптимизатора
не повторяются. CUDA OOM и ошибки CUDA-контекста прерывают запуск.

### Настройка архитектуры

Пресеты `models/deeplob@model=v2` и `v3` используют ту же модель и общий
train → validation → checkpoint → load → build workflow. В participant notebook
по умолчанию выбран `v2`. Прежний `v1` и артефакты без новых параметров
сохраняют прежнюю структуру и имена весов.

| Параметр | Допустимые значения | v1 | v2 | v3 |
|---|---|---:|---:|---:|
| `early_temporal_layers` | целое ≥0 после каждого из двух первых пространственных слоёв | 2 | 0 | 0 |
| `late_temporal_layers` | целое ≥0 после сжатия ширины до 1 | 2 | 2 | 1 |
| `auxiliary_encoder` | `cnn` / `mlp` | cnn | cnn | mlp |
| `grouped_instruments` | `true` / `false` | false | true | true |
| `inception_channels` | положительное целое, на каждую из трёх веток | 64 | 64 | 32 |
| Состояния | вычисляются по слоям | 23 | 9 | 6 |

`cnn` ветка a использует три пространственные свёртки и настроенные временные
слои. `mlp` использует `Linear(8, auxiliary_channels) → LeakyReLU`; отдельной
проекции и временного состояния у неё нет. Её историю обрабатывают общие
Inception и LSTM. `use_projection` управляет проекциями инструментов и CNN-ветки a.

`conv_channels`, `instrument_channels`, `auxiliary_channels`, `hidden_size` —
положительные целые. `input_size` фиксирован на 112, `output_size` на 2;
`negative_slope` — конечное число ≥0, `use_projection` — bool. Менять параметры
архитектуры нужно при создании нового эксперимента. Продолжение checkpoint
сохраняет архитектуру и веса сохранённой модели.

Групповые Conv обрабатывают i0/i1 разными весами; взаимодействие инструментов
начинается в общем Inception. Буферы состояния остаются ответственностью сети.
Новые ZIP используют deployment4: экспорт и runtime вычисляют количество
состояний по конфигурации. Runtime привязывает входы/выходы к постоянной памяти,
чередует два банка состояния и проверяет все их значения общей операцией.
Прежние deployment2 GRU и deployment3 DeepLOB поддерживаются без изменения.

Повторный локальный замер фактических ZIP дал примерно 1.66×/1.43× времени GRU
для v2/v3 на одном CPU. Это измерения скорости; они не доказывают качество и
прохождение скрытого теста. При переключении пресета требуется обучение.

### Ветки истории v4 и v5

Пресеты `models/deeplob@model=v4` и `v5` дополняют компактную CNN/Inception
архитектуру v3 причинными признаками. Внешний вход сохраняет 112 колонок.

| Пресет | Дополнительных признаков | Параметров | Состояний |
|---|---:|---:|---:|
| v4 | 48 | 92 266 | 7 |
| v5 | 94 | 93 738 | 7 |
| v6 | 94 | 97 420 | 7 |

`extra_feature_names` задаёт упорядоченные имена производных: `p_ema_4_i0_p8`
означает EMA однособытийных изменений `i0_p8`, а `vt_delta_16_i0_v4` — разность
текущего `i0_v4` и значения 16 событий назад. EMA ценовых колонок поддерживают
span 4/16/64; EMA и разности объёмных/торговых колонок — 4/16.
Первая разность и EMA равны нулю; лаговая разность равна нулю до появления
достаточной истории. Полные списки находятся в YAML соответствующего пресета.

Дополнительная ветка вычисляет признаки из канонического входа перед
обучаемыми проекциями. MLP `48/94 → 32 → 16` с LeakyReLU объединяется с 96
выходами Inception перед LSTM с входом 112 и hidden_size 64. Параметры MLP:
`extra_hidden_size`, `extra_output_size`. Пустой `extra_feature_names` отключает
ветку и сохраняет прежние архитектуры и имена весов.

История последних 16 событий, EMA и флаги доступности прошлого упакованы в одно
состояние перед `h,c`. Оно переносится между чанками и сбрасывается между батчами
вместе с остальными состояниями. Вычисление признаков входит в ONNX и автономный
ZIP. Веса v3 не загружаются в v4/v5 напрямую: форма входных весов LSTM отличается.

Для чанков длиннее одного события лаги и EMA рассчитываются векторизованно.
Одиночное событие использует прежний последовательный расчёт, поэтому
пошаговый ONNX сохраняет исходные вычисления. Параметры, имена буферов и формат
истории прежние: существующие веса и чекпоинты v4/v5 загружаются без конвертации.
Параллельное суммирование EMA меняет округление FP32; результаты разных
разбиений на чанки сравниваются с численным допуском. При обучении это может
изменять траекторию обновления весов.

Для запуска обучения через общий workflow:

```bash
uv run python -m hft.scripts.train.train '~models/gru@model' '+models/deeplob@model=v4' outputs.artifact=artifacts/deeplob-v4
```

Для v5 замените пресет и выходной путь. При повторных запусках выбирайте новый
путь артефакта. Отбор признаков основан на исследовании бустингов;
качество v4/v5 оценивается отдельным сравнением с v3 на одинаковых данных.

### Прямой путь к прогнозу v6

Пресет `models/deeplob@model=v6` наследует v5 и включает `use_fast_head: true`
с `fast_head_hidden_size: 32`. Прогноз равен сумме выхода существующей
LSTM-головы и MLP `112 → 32 → 2`, получающей входное представление LSTM:
выходы CNN/Inception и дополнительной ветки признаков. Такая ветка позволяет
использовать причинные признаки напрямую, обходя сжатие в состояние LSTM.

Последний слой MLP начинается с нулевых весов и смещения; это сохраняется
при сбросе параметров перед fresh fit. В процессе обучения поправка становится
обучаемой. Новых streaming-состояний нет: v6 использует семь состояний v5.
Архитектура ветки и её веса входят в обычные metadata/weights и ONNX.

Чтобы выбрать v6 в общем workflow, задайте
`'~models/gru@model' '+models/deeplob@model=v6'` и отдельные пути outputs.
Функция потерь относится к настройкам обучения; пресет версии описывает сеть.

### Обучение на GPU

В окружении с CUDA-сборкой PyTorch выберите `training=research_gpu` для
рецепта AK (`device: cuda`, `batch_size: 4`, `chunk_length: 256`) или
`training=gpu` для общего GPU-пресета (`batch_size: 16`, `chunk_length: 100`).
Размер группы батчей и чанка можно переопределить.
Перед запуском проверьте `torch.cuda.is_available()` именно в выбранном окружении.
Инструкции установки: [PyTorch](https://pytorch.org/get-started/locally/).

`CUDA_PYTHON` в примере — путь к Python отдельного CUDA-окружения с установленным
пакетом проекта. `--no-project` позволяет использовать это окружение без
автоматической синхронизации с другим окружением проекта.

```bash
uv run --no-project --python "$CUDA_PYTHON" python -m hft.scripts.train.train training=research_gpu '~models/gru@model' '+models/deeplob@model=v4' training.learning_rate=0.0003 outputs.artifact=artifacts/deeplob-v4-cuda
```

Сеть, чанки и таргеты переносятся на CUDA существующим общим циклом обучения.
Валидация использует независимый снимок сети на устройстве обучения:
при `training.device=cuda` — GPU, при `training.device=cpu` — CPU.
Сохранённый артефакт
загружается на CPU и экспортируется в прежний CPU submission. Для проверки
ускорения измеряйте весь шаг вместе с вычислением производных признаков:
последовательное обновление EMA может ограничивать загрузку GPU.

### Исходная архитектура v1

`hft.models.DeepLOBModel` использует те же `fit`, `save`, `load_model`,
validation и checkpoint, что и GRU. Вход — строго 112 признаков в порядке
`FEATURE_COLUMNS`; перестановка и обучаемые проекции находятся внутри сети
и экспортируются в ONNX. Проекции отключаются при создании новой модели
через `use_projection=False`. Fresh fit восстанавливает единичную матрицу;
продолжение из checkpoint сохраняет обученные веса проекций.

```python
from hft.models import DeepLOBModel

model = DeepLOBModel()
model.fit(train_data, val_data=valid_data, training=training,
          checkpoint_dir=checkpoint_dir)
model.save(artifact_path)
```

Общее семейство Hydra: `models/base -> models/deeplob/base -> v1`.
При использовании общего workflow замените группу GRU:
`'~models/gru@model' '+models/deeplob@model=v1'`; пути outputs задаются отдельно.
У каждого временного слоя свой буфер прошлых входов. Состояние сети содержит
18 буферов CNN, три буфера Inception и `h,c` LSTM. Методы сети `initial_state`
и `detach_state` управляют их жизненным циклом; общий training не разбирает
структуру. Состояние переносится между чанками и сбрасывается между батчами.
Checkpoint хранит позицию на границе батча, поэтому runtime-буферы в него
не входят. Продолжение использует существующий контракт load → fit и новый
checkpoint_dir.

Прежний deployment версии 3 описывает каждый из 23 ONNX-входов состояния именами,
формой и dtype. Runtime сверяет описание с графом, сбрасывает все буферы при
смене батча и отвергает неверный порядок строк или нечисловое состояние.
Формат ZIP и лимит размера общие с GRU; deployment версии 2 остаётся доступным.

## Общий контракт

`BaseModel.fit(train_data, val_data=None, training=..., checkpoint_dir=None)` обучает модель и
возвращает её.
`SequenceDataset` читает Parquet по одному полному батчу, не
загружая весь датасет.

`model.predict(data)` возвращает итератор `PredictionBatch`. В каждом элементе
есть один батч в поле `sequence` и `predictions` формы `(20000, 2)`, включая прогрев.
Собирать все предсказания большого датасета в один массив не требуется.

`model.create_predictor()` создаёт независимый снимок весов и памяти.
`predictor.predict_step(features)` принимает `(num_features,)` и возвращает `(2,)`;
`predictor.reset()` начинает новый батч. Изменение исходной
модели через fit не изменяет уже созданный предиктор.

`save(path)` сохраняет новую или пустую директорию артефакта;
`load_model(path)` восстанавливает модель. Обычный save и создание predictor
доступны после fit или load.

`PyTorchModel` — абстрактный наследник `BaseModel` с общими `fit/save/load`. Цикл в
`models/training.py` управляет AdamW, устройством, эпохами, validation,
статистикой и checkpoint. Конкретная модель создаёт сеть в `__init__`,
описывает `forward` и реализует `fit_batch` для группы батчей.
Recurrent-сеть определяет `initial_state(batch_size)` и `detach_state(state)`.
Общий `fit_recurrent_batch` создаёт состояние один раз в начале группы батчей,
передаёт его следующему чанку и отделяет от графа градиентов. Формат состояния
определяет сеть: например, GRU использует hidden, LSTM — hidden/cell.

Новая модель объявляет уникальный строковый идентификатор `model_kind`
(например, `"gru"`) и передаёт в `PyTorchModel`
сеть и словарь аргументов своего конструктора `architecture`. Общий
`load_model` выбирает зарегистрированный класс по этому типу; его модуль
нужно импортировать перед загрузкой. Все модели сохраняются общей `save_model`.
При новом fit веса стандартных слоёв инициализируются заново с `training.seed`;
архитектура и гиперпараметры сохраняются. Если сеть содержит собственный
`nn.Parameter`, созданный вне стандартного слоя, модель определяет его
инициализацию в `reset_parameters`. При продолжении из checkpoint загруженные
веса сохраняются.

`optimizer_steps` — накопленное число вызовов `optimizer.step()`.
Checkpoint записывает номер эпохи и позицию следующего батча. Например,
после сохранения на батче №1000 продолжение начинается с батча №1001.
Создание и оценка validation-снимка восстанавливают глобальные генераторы
Python, NumPy и PyTorch, включая уже инициализированные CUDA devices и ошибки.

## Признаки и группы батчей

`SequenceDataset(..., feature_columns=columns)` выбирает признаки в порядке
списка `columns`. В notebook этот список можно подбирать обычным Python-кодом;
у каждого эксперимента свой датасет и отдельный экземпляр модели. Train и
validation одного эксперимента используют одинаковый список и порядок.

`data.feature_columns` — необязательная настройка для CLI: `null` использует
схему соревнования. `model.input_size` задаёт число входных признаков
`num_features`; при `null` CLI определяет его из данных.
Артефакт хранит число входных признаков и доступные имена колонок в `input_schema`.
Модель проверяет их при обучении и предсказаниях.

Например, в одном notebook можно сравнить 112 и 80 признаков:

```python
# columns_112 и columns_80 — подобранные в notebook списки в нужном порядке.
train1 = SequenceDataset(train_path, feature_columns=columns_112)
valid1 = SequenceDataset(valid_path, feature_columns=columns_112)
train2 = SequenceDataset(train_path, feature_columns=columns_80)
valid2 = SequenceDataset(valid_path, feature_columns=columns_80)

model1 = instantiate(model_config1, input_size=len(train1.feature_columns))
model2 = instantiate(model_config2, input_size=len(train2.feature_columns))
model1.fit(train1, val_data=valid1, training=training)
model2.fit(train2, val_data=valid2, training=training)
```

Оба датасета читают один train-файл, каждый — свои признаки. Изменение состава
одного эксперимента не меняет другой. Удачные списки и настройки модели можно
сохранить в отдельных YAML. В самостоятельном конфиге notebook список может
лежать, например, в `features.columns`:

```python
cfg1 = OmegaConf.load("experiments/cnn_112.yaml")
cfg2 = OmegaConf.load("experiments/cnn_80.yaml")
train1 = SequenceDataset(train_path, feature_columns=cfg1.features.columns)
train2 = SequenceDataset(train_path, feature_columns=cfg2.features.columns)
```

`OmegaConf.load` читает самостоятельный YAML. Для конфигов с Hydra defaults
используйте `compose_notebook_config`, как в примере ниже. В CLI список передаётся
через `data.feature_columns`. Отдельные файлы с данными для каждого списка
создавать не требуется.

Вычисление производных признаков размещается внутри `forward` сети и входит
в ONNX. Например, сеть может принять 7 признаков, вычислить ещё 2 и подать
во внутренний слой 9; predictor и submission принимают вектор из 7 признаков. Конкретные
преобразования определяет архитектура модели. Обученная модель принимает
зафиксированную при обучении схему входа.

`training.batch_size: 16` объединяет до 16 батчей для совместного обучения.
При `chunk_length: 100` вход сети имеет форму `[16, 100, num_features]`; у каждого
батча своё состояние. Совместная обработка чанков группы батчей даёт один шаг
оптимизатора. Чанк прогрева без обучаемых строк только обновляет состояние.
Последняя группа батчей может быть меньше заданного `batch_size`.
Значение `batch_size: 1` сохраняет обработку по одному батчу.

`log_every_sequences` задаёт частоту вывода loss, WP по каждой цели, общего WP
и диагностики градиентов. Счётчик измеряется в батчах. Сообщение появляется
после завершения группы батчей, когда пройдено очередное кратное заданного
значения. Статистика накапливается с предыдущего сообщения.

Например, при `batch_size: 16` и `log_every_sequences: 5` вывод появляется
после 16, 32, 48 батчей: каждая законченная группа батчей пересекает очередную
отметку вывода. При `log_every_sequences: 80` сообщение появляется после
каждых пяти групп батчей: на 80, 160, 240 батчах.

Loss и WP объединяются по обработанным данным; clipping учитывается по шагам
оптимизатора. Скорость обучения группами батчей зависит от устройства и размера сети.

## Validation внутри эпохи

В YAML seed выборки наследует training.seed; явный validation_sample_seed
позволяет зафиксировать его отдельно. Параметры мониторинга:

```yaml
training:
  validation_every_batches: 1000
  validation_sample_batches: 50
  validation_sample_seed: ${training.seed}
  batch_size: 16
outputs:
  checkpoints: checkpoints/gru-run-1
```

`training.validation_every_batches` задаёт частоту **проверки качества**.
Значение `0` отключает mini-validation, включая проверку
перед обучением. Обычная validation в конце эпохи остаётся при переданном
val_data. Например, при 2500 train-батчах и `validation_every_batches: 1000` mini-validation
выполняется на счётчиках 0, 1000, 2000, а в конце эпохи — обычная validation.

При chunk_length=100 группа батчей по 20 000 строк даёт 200 шагов AdamW.
Группа батчей заканчивается точно на границе validation: при batch_size=16 после
992 батчей следующая группа батчей содержит 8, после неё выполняется проверка на 1000.

В общем `hft/configs/training/default.yaml` mini-validation выключена (`0`),
а `outputs.checkpoints=null`.
Для короткой проверки можно переопределить `training.validation_every_batches=0`.

`experiment.name` — имя запуска, которое подставляется в пути результатов.
Для нового запуска используйте новое имя: существующие
результаты не перезаписываются.

До первого обновления и каждые 1000 завершённых train-батчей общий цикл проверяет
одни и те же 50 случайно выбранных validation ID. Счётчик продолжается
между эпохами. Батчи обрабатываются целиком, включая прогрев; WP считается
совместно по строкам `need_prediction & is_scored`.

Выборка охватывает весь validation-файл, даже если обычный val_data ограничен
`max_sequences`. Отчёт mini содержит фактические ID и scope=mini; ограниченная
epoch-end оценка помечается scope=limited. В конце эпохи выполняется обычная
validation; именно она выбирает лучшие итоговые веса.

После mini-validation и в конце эпохи сохраняются текущие веса и позиция.
Независимое сохранение задаёт `checkpoint_every_batches=1000`.
Ноль отключает этот триггер. Порог проверяется после завершения группы батчей. Совпавшие события создают один checkpoint.
`checkpoint_dir` включает сохранения и при отсутствии val_data.

`model.history` содержит итоги эпох, `model.train_history` — промежуточные
наблюдения, `model.validation_history` — mini-validation. `train_history_every_batches=5`
управляет записями независимо от вывода `log_every_sequences`. Истории доступны
сразу после загрузки и входят в обычный итоговый артефакт. Промежуточный
train record помечен scope=epoch_to_date: MSE и WP накоплены с начала текущей эпохи.
Checkpoint хранит также остаток статистики между записями.

## Продолжение и дообучение

```python
from hft.models import TrainingConfig, load_model

model = load_model(checkpoint_path)
model.fit(
    train,
    val_data=valid,
    training=TrainingConfig.from_config({
        **model.resolved_config["training"],
        "mode": "resume", "epochs": 10000, "device": "cuda",
    }),
    checkpoint_dir=project_root / "checkpoints/continued",
)
```

`training.mode` выбирает поведение:

| Режим | Начальные веса | Значение epochs |
|---|---|---|
| auto | Checkpoint продолжает; другой fit сбрасывает параметры | Прежняя семантика текущего запуска |
| fresh | Сброс параметров существующей сети с seed | Число эпох нового запуска |
| resume | Текущие веса и позиция checkpoint | Общее целевое число эпох этапа |
| finetune | Веса fitted/loaded модели | Число дополнительных эпох нового этапа |

Для дообучения с другим learning rate и длиной чанка:

```python
model = load_model(artifact_path)
model.fit(
    train,
    val_data=valid,
    training=TrainingConfig(
        mode="finetune", epochs=5000, learning_rate=1e-4,
        chunk_length=64, device="cuda",
    ),
    checkpoint_dir=project_root / "checkpoints/finetune",
)
```

Истории предыдущих этапов сохраняются с stage_id. Finetune начинает новый
счётчик и расписание, допускает смену LR, chunk_length, размера группы батчей,
weight decay, clipping и источника данных с совместимой входной схемой.
Исходные веса оцениваются как baseline нового этапа; последующее ухудшение
validation не теряет этот вариант. Resume проверяет исходные файлы, маски,
порядок, лимиты, архитектуру и алгоритмические параметры. Можно увеличить
целевое epochs, сменить устройство, каталог выходов и параметры наблюдения.
DDP resume сохраняет число rank. Checkpoint без сохранённых моментов и RNG
используют новый AdamW с предупреждением. AK epoch checkpoint с прежним
`resume` payload читаются через совместимый адаптер.

`optimizer_policy=auto` восстанавливает AdamW новых checkpoint при resume и
создаёт новый AdamW при finetune. `reset` явно сбрасывает моменты; `restore`
требует сохранённое состояние. Resume восстанавливает RNG независимо от
политики AdamW. При finetune с restore моменты сохраняются, LR и weight decay
берутся из нового конфига, расписание начинается заново.

`_resume_state` содержит загруженную позицию следующего батча, конфигурацию,
счётчики и статистику. Hidden сети создаётся для каждого батча. Пользователь
управляет продолжением через training.mode. Новые checkpoint сохраняют AdamW
и RNG каждого rank вместе с текущими весами. Итоговый обычный save сохраняет
выбранные лучшие веса и истории; позиция последних весов к ним не приписывается.

## Устойчивость и learning rate

Перед optimizer.step проверяются предсказания, state, loss и градиенты.
Большая конечная норма обрабатывается clipping с float64 нормой.
`stability.mode=skip` очищает градиенты и пропускает плохой update, сохраняя
веса и Adam state. Для следующего чанка используется конечный detached state;
при его отсутствии состояние группы батчей сбрасывается. Пропущенные участки
исключаются из метрик с явными счётчиками и событиями в statistics.

`stability.mode=retry_shorter` повторяет участок от hidden-before с длиной
подчанка вдвое меньше, минимум 16, максимум три повтора. Только успешная попытка
делает один update на исходный участок. Ошибки чтения/схемы передаются вызывающему
коду. `raise` оставляет строгую диагностику. Плохие updates видны и при выключенном
train-выводе. Частые пропуски помечают запуск unstable.

`scheduler.kind=constant|linear|cosine` управляет LR. Для linear/cosine требуется
положительное decay_updates; min_learning_rate задаёт нижнюю границу.
Расписание продвигается только успешным update и восстанавливается при resume.
Увеличение epochs не меняет его горизонт.

## GPU и две GPU

[Справочник каждого параметра и примеры](training_parameters.md).
Обычный YAML содержит настройки запуска; training=advanced открывает настройки
диагностики, загрузки и подбора.

```bash
uv run python -m hft.scripts.train.train training=gpu \
  data.train=data/train.parquet data.valid=data/valid.parquet \
  outputs.artifact=artifacts/run-1 outputs.checkpoints=checkpoints/run-1

uv run torchrun --standalone --nproc_per_node=2 -m hft.scripts.train.train \
  training=ddp data.train=data/train.parquet data.valid=data/valid.parquet \
  outputs.artifact=artifacts/run-2 outputs.checkpoints=checkpoints/run-2
```

GPU-пресет даёт начальную группу батчей 16 и chunk_length=100. Эти значения —
стартовые настройки. `training.batch_size` глобален и при DDP. У каждого rank
своя часть группы батчей; неполный хвост сохраняет все реальные батчи, dummy
наблюдения не входят в метрику. Решения skip/retry согласуются между rank;
validation и запись файлов выполняются rank 0.

Для прежнего рецепта AK на одной GPU доступен `training=research_gpu`: группа
батчей 4, чанк 256, `loader.num_workers=0`. Эти параметры повторяют исходный
пресет AK, но скорость объединённого кода нужно измерить заново. DDP запускается
отдельно через `training=ddp` и `torchrun`.

Во время fit validation использует training.device, training.batch_size и
training.chunk_length. Обычный model.predict и потоковый predictor сохраняют CPU-путь.
Для отдельной оценки задайте `evaluation.device=cuda`, batch_size и chunk_length.
`evaluation.checkpoints=[path1,path2]` сравнивает checkpoint на одинаковых данных
и маске, сохраняет рейтинг с путями и выбирает лучшего. Mini и full/limited
оценки сравниваются отдельно.

`loader.num_workers` включает упорядоченный DataLoader. CUDA-путь готовит
features/targets/masks один раз на группу батчей; pinned memory, отдельный copy
stream и ограниченный prefetch позволяют пересекать подготовку с вычислениями.
`loader.prefetch_groups=0` выключает этот путь для контрольного сравнения.

`profiling.enabled=true` включает короткие пробы с CPU/CUDA ranges и, при
указанном profiling.trace_dir, Chrome trace. `tuning.enabled=true` сравнивает
размеры группы батчей на независимых копиях модели при заданном chunk_length,
учитывает OOM/NaN и запас памяти, сохраняет таблицу измерений. Пробы не продвигают
позицию основного обучения. При resume подбор повторно не запускается.
Для DDP подбор и profiling запускайте через CLI: каждый кандидат получает
отдельный torchrun и отдельную process group. Результат сохраняется в
outputs/training-probes-<run-id>/; основной запуск получает выбранный конфиг.

Оценивать ускорение следует по строкам/сек на одинаковых батчах с прогревом,
сравнивая одну и две T4. Trace позволяет проверить ожидание CPU и передачу
данных. GPU utilization дополняет измерение пропускной способности.

## Конфигурация Hydra

Общие конфиги установлены вместе с `hft`:

```text
configs/workflow.yaml
configs/data/connectome.yaml
configs/training/default.yaml
configs/models/base.yaml
configs/models/gru/base.yaml
configs/models/gru/v1.yaml
configs/models/gru/v2.yaml
```

Композиция идёт от общей базы через базу семейства к версии. Версии содержат
только отличия. Выбранная модель находится в `cfg.model`:

```sh
uv run python -m hft.scripts.train.train "models/gru@model=v2" data.max_sequences=1
```

Посмотреть итоговый конфиг без обучения:

```sh
uv run python -m hft.scripts.train.train --cfg job
```

Конфиг участника может добавлять `pkg://hft.configs` в `hydra.searchpath`,
переопределяя локальные версии. Ядро не знает структуры participants.
Все относительные пути данных и артефактов отсчитываются от `project_root`,
а не от директории YAML. Скрипты по умолчанию запускаются из корня репозитория;
из другой директории передавайте `project_root` явно. В ноутбуке helper получает
этот корень аргументом.

## Пример ноутбука

Это короткая проверка на одном train-батче и одном validation-батче:
`data.max_sequences=1` ограничивает чтение для быстрой проверки запуска.
Для обучения на всех батчах задайте `data.max_sequences=null`.

```python
from pathlib import Path
from hydra.utils import instantiate
from hft.configuration import compose_notebook_config, resolve_path
from hft.data import SequenceDataset
from hft.evaluation import evaluate
from hft.models import TrainingConfig, load_model

project_root = next(
    p
    for p in (Path.cwd(), *Path.cwd().parents)
    if (p / "pyproject.toml").is_file() and (p / "src/hft").is_dir()
)
cfg = compose_notebook_config(
    project_root / "src/hft/configs",
    "workflow",
    project_root=project_root,
    overrides=[
        "data.max_sequences=1",
        "model.hidden_size=16",
        "training.validation_every_batches=0",
    ],
)
train = SequenceDataset(
    resolve_path(project_root, cfg.data.train),
    max_sequences=cfg.data.max_sequences,
    feature_columns=cfg.data.feature_columns,
)
valid = SequenceDataset(
    resolve_path(project_root, cfg.data.valid),
    max_sequences=cfg.data.max_sequences,
    feature_columns=cfg.data.feature_columns,
)
model = instantiate(cfg.model, input_size=len(train.feature_columns))
model.fit(train, val_data=valid, training=TrainingConfig.from_config(cfg.training))
model.save(resolve_path(project_root, cfg.outputs.artifact))
loaded = load_model(resolve_path(project_root, cfg.outputs.artifact))

# Предсказания одного батча собираются в NumPy.
batch = next(loaded.predict(valid))
predictions = batch.predictions
targets = batch.sequence.targets
report = evaluate(loaded, valid, split="valid", max_sequences=cfg.data.max_sequences)
report
```

При повторном эксперименте задавайте новый `outputs.artifact`: существующий
непустой артефакт не перезаписывается. Предсказания не обрезаются; обрезка
до `[-2, 2]` применяется только внутри официальной метрики.
В коротком примере mini-validation явно отключена. Для мониторинга задайте
`validation_every_batches` и передайте `checkpoint_dir`, как в примере продолжения выше.

## Обучение и метрика

Обучение использует AdamW и MSE по исходным таргетам. Последовательность
обрабатывается соседними фрагментами `training.chunk_length`. Память между
ними переносится, история градиентов обрывается через detach. Шаги 0–98
влияют на память, но исключаются из loss. Между последовательностями память
сбрасывается. Fresh fit начинает обучение заново с заданным seed;
загруженный checkpoint продолжает его с сохранённой позиции.

Если validation включён, после каждой эпохи рассчитывается глобальная метрика
и восстанавливаются веса лучшей эпохи. Без validation сохраняется последняя.

### Отчётность при обучении на CUDA

Общий recurrent helper для GRU и DeepLOB накапливает статистику и предсказания
на GPU до завершения группы батчей. После группы батчей предсказания возвращаются
независимыми float32 NumPy-массивами, а статистика готова для вывода, метрики,
валидации и checkpoint. Порядок накопления loss и диагностики clipping сохраняется.
CPU-путь извлекает эти значения на каждом чанке.

Оптимизация применяется автоматически при обучении на CUDA. Loss, backward,
проверки конечности и clipping выполняются перед каждым шагом оптимизатора,
как и при обычном расчёте. При DEBUG сохраняются сообщения каждого чанка;
их вывод требует дополнительных синхронизаций.

Буфер предсказаний занимает `batch_size × 20000 × 2 × 4` байт: для группы
из 32 батчей это 4.88 MiB VRAM. При `collect_predictions=False` этот буфер
не выделяется; статистика возвращается полностью. Буферы отчётности освобождаются
после группы батчей и не входят в состояние checkpoint.

### Прогресс обучения PyTorch

При `batch_size=1` значение `training.log_every_sequences=5` выводит статистику
после каждых пяти батчей. При совместном обучении вывод ждёт завершения группы
батчей, как в примерах выше. В конце эпохи выводится оставшаяся статистика. Значение `0`
отключает train-прогресс; validation продолжает выводиться. Настройка работает
и в ноутбуке, и в CLI. Статистика отправляется через Loguru в стандартный
stderr; настраивать logger для обычного запуска не требуется. Собственные
Loguru sinks можно подключить для записи в файл без изменений модели.

Пример формата с условными числами:

```text
epoch=1/5 seq=15 | loss=0.842 wp_t0=0.091000 wp_t1=0.063000 weighted_pearson=0.077000 | grad_norm_max=8.4 clipped=30.0% | elapsed=02:15:30
```

- `seq` — количество обработанных батчей в текущей эпохе.
- `loss` — MSE по исходным таргетам с предыдущего сообщения с учётом числа выбранных строк.
- `wp_t0`, `wp_t1`, `weighted_pearson` — метрика с обрезкой до `[-2, 2]`
  по всем строкам `need_prediction`, обработанным с предыдущего сообщения.
  Метрика накапливается совместно по батчам. Train-статистика использует прогнозы
  из обучения, когда веса меняются. Маска `is_scored` применяется к validation.
- `grad_norm_max` — максимальная общая норма градиентов до clipping с предыдущего сообщения.
- `clipped` — процент обновлений весов, на которых градиенты были уменьшены;
  показывает частоту срабатывания clipping.
- `elapsed` — активное время обучения в формате `HH:MM:SS`, включая
  завершённую валидацию. Оно не сбрасывается между эпохами; продолжение
  восстанавливает накопленное время без простоя после остановки.

Строка `epoch_end` содержит loss и Pearson train за всю эпоху с префиксом `train_`,
а также статистику градиентов за эпоху,
валидационные `valid_wp_t0`, `valid_wp_t1`, `valid_weighted_pearson`, если
validation передан, и `best_epoch`. Для train не требуется дополнительный
проход по данным: хранятся прогнозы только текущей группы батчей
и взвешенные моменты с предыдущего сообщения и начала эпохи.

Для поиска всплесков градиентов можно дополнительно включить DEBUG у logger
`hft.models.training`: сообщения содержат `seq_ix`, границы фрагмента, loss и норму
до clipping. Этот подробный вывод независим от `log_every_sequences`.

Например, вывод каждые 10 батчей:

```sh
uv run python -m hft.scripts.train.train training.log_every_sequences=10
```

Официальная оценка выбирает `need_prediction & is_scored`, объединяет
взвешенные моменты по всем последовательностям и усредняет две корреляции
по таргетам. Средние корреляции отдельных последовательностей не используются.
Внешняя маска сопоставляется по `(seq_ix, step_in_seq)`; при наличии встроенной
маски значения должны совпасть. Для диагностической оценки train явно задайте:

```sh
uv run python -m hft.scripts.evaluate.evaluate data.split=train data.scoring_policy=need_prediction data.max_sequences=1 outputs.report=outputs/train-diagnostic.json
```

## Полный запуск одной экспериментальной версии

```sh
uv sync --locked
uv run python -m hft.scripts.train.train data.max_sequences=1 outputs.artifact=artifacts/experiment-01
uv run python -m hft.scripts.validate.validate data.max_sequences=1 outputs.artifact=artifacts/experiment-01 outputs.report=outputs/experiment-01-valid.json
uv run python -m hft.scripts.build_submission.build_submission outputs.artifact=artifacts/experiment-01 outputs.submission=outputs/experiment-01.zip
```

`data.max_sequences=1` — проверка на одной последовательности, а не полный
validation score. Уберите ограничение для полного эксперимента. CUDA можно
выбрать через `training.device=cuda`, если она доступна; submission работает на CPU.

Артефакт и checkpoint содержат ровно два файла:

```text
weights.pt
metadata.yaml
```

`weights.pt` содержит CPU-тензоры `current` и, у checkpoint с выбранной лучшей
эпохой, `best`. Продолжение использует current; best сохраняется отдельно,
чтобы ухудшение дальнейших эпох не потеряло прежний результат. Новые checkpoint
формата 4 хранят также `optimizer` и `rng` для точного продолжения. Загрузчик
принимает прежние AK checkpoint формата 4 с полем `resume` и старые checkpoint
формата 3 без состояния оптимизатора. Повреждённый payload отклоняется до
обновления весов.
`metadata.yaml` объединяет тип, архитектуру, полный конфиг, историю, схему входа `input_schema`,
`training_state`, отчёты `validation` и `full_validation`.
Пара файлов публикуется после полной записи во временный каталог.
Поддерживаются metadata версий 3/4 и TrainingState версий 2/3.

ZIP содержит только `solution.py`, `model.onnx` и `deployment.json`. Модель
экспортируется на один шаг с явными состояниями: hidden для GRU, набор тензоров
по архитектуре для DeepLOB (v1/v2/v3/v4/v5/v6: 23/9/6/7/7/7). PyTorch и ONNX сравниваются
с допусками float32. Распакованный callback запускается независимо, проверяются
прогрев, сброс памяти, повторяемость и размер до 20 000 000 байт.
В сообщении сборщика есть численная погрешность и скорость проверочного прогона.
Полный скрытый тест и целевая Linux-среда проверяются отдельно.
Для экспорта используется TorchScript-экспортёр PyTorch.

## Семейство бустингов XGBoost

`models/boosting/v1` выбирает одну нативную XGBoost-модель с совместным
предсказанием `t0` и `t1`. Внешний вход — канонические 112 колонок, внутренний —
фиксированные 192 признака: 98 исходных, 31 price EMA, 51 volume/trade EMA и
12 лаговых разностей. История обновляется на каждом событии и сбрасывается
между батчами; терминология — в [Termins.md](../Termins.md).

Версия выбирает подготовку признаков перед общим XGBoost:

| Конфиг | Рецепт | Внутренние признаки |
|---|---|---:|
| `models/boosting/v1` | A-192 | 192 |
| `models/boosting/v2` | B-252: A-192, RESID, LEAD, DETREND, BOCPD, групповые PCA | 252 |
| `models/boosting/v3` | MICRO4 B: собственный F2, групповые PCA, события | 732 |

Для v2 BOCPD калибруется по соседним изменениям полных выбранных train-батчей,
а PCA — по выбранным обучающим строкам. Для v3 параметры PCA и пороги событий
рассчитываются на первых выбранных train-батчах: по умолчанию
`model.feature_calibration.max_train_batches=64` и
`model.feature_calibration.rows_per_batch=256`. Порог событий повторяет
исходный MICRO4: q90 разностей конкатенации выбранных строк. На validation
и в submission используются сохранённые параметры. При fresh fit они
рассчитываются заново на выбранном train.

В генераторе v3 массивы PCA, событийных порогов и индексы групп готовятся
один раз при инициализации. Между батчами сбрасывается история; сохранённые
параметры калибровки и формулы признаков остаются прежними.
Признаки собираются в переиспользуемом рабочем буфере; каждый вызов возвращает
независимую копию, которую следующие события и сброс истории не перезаписывают.
В ONNX submission v3 также переиспользуются привязанные через I/O binding
входной и выходной CPU-буферы. Возвращаемые прогнозы остаются независимыми
копиями; другие версии используют прежний способ вызова ONNX Runtime.

При обучении и нативной оценке `transform()` для v3 использует пакетный
NumPy-расчёт. Он сохраняет состояние между частями батча и совместим
с одиночными вызовами `update()`. На двух реальных батчах признаки,
состояния и прогнозы совпали побитово с построчным эталоном; локальный
проход «признаки + деревья + метрика» ускорился примерно в 4.7 раза
без учёта чтения Parquet. Это замер на заранее загруженных данных,
а не обещание такого же ускорения всего workflow. Построчный путь
submission и веса при этом не меняются.

v2 наследует параметры деревьев v1. v3 задаёт depth 6 и доли строк/признаков
0.8. Число раундов и learning rate выбираются отдельно через training;
для исходного режима MICRO4 задайте `training.rounds=256`
и `training.learning_rate=0.05`. Все три версии обучаются с обычным MSE.

Нативные обучение, загрузка и операции реестра с XGBoost требуют Python 3.12.
Python 3.11 остаётся поддерживаемым для прежних моделей и автономного ONNX ZIP.
Для отдельного окружения проекта:

```sh
UV_PROJECT_ENVIRONMENT=.venv-boosting uv sync --locked --python 3.12 --no-default-groups
UV_PROJECT_ENVIRONMENT=.venv-boosting uv run --locked python -m hft.scripts.train.train \
  training=boosting '~models/gru@model' '+models/boosting@model=v1' \
  data.valid_mask=data/valid_mask.parquet \
  outputs.artifact=artifacts/boosting-v1 outputs.checkpoints=outputs/boosting-v1-checkpoints
```

Для B-252 замените `+models/boosting@model=v1` на
`+models/boosting@model=v2`, для MICRO4 B — на `+models/boosting@model=v3`.
Укажите отдельные пути артефактов, checkpoint и отчёта для каждого запуска.

По умолчанию обучение выбирает 512 train-батчей с seed 42 и по 1024
равномерных post-warmup строки на батч. Признаки рассчитываются по полному
батчу до выбора строк. `training.max_train_batches=null` выбирает все
train-батчи; `training.rows_per_batch=null` — все допустимые строки.
`data.max_sequences` дополнительно ограничивает источник, включая validation.
Размер матрицы увеличивается вместе с обоими training-лимитами.

`training.device=cuda` — значение по умолчанию, `cpu` или `cuda:N` задаются
явно. Недоступная CUDA и OOM прерывают запуск; размер выборки и устройство
автоматически не меняются. `training.rounds=300` задаёт число boosting rounds,
`training.learning_rate` — шаг бустинга. Параметры дерева находятся в model.
Эпохи, AdamW, gradient clipping и размер группы recurrent-обучения к этому
пресету не применяются.

`training.early_stopping_rounds=null` отключает раннюю остановку. Положительное
значение включает мониторинг глобального WP на фиксированной выборке до
`training.validation_sample_batches=32` validation-батчей. Используются только
официально оцениваемые строки; выборка задаётся `validation_sample_seed`.
В prediction и ONNX экспортируется префикс до лучшего раунда. Итоговый WP
вычисляется потоково на всём переданном validation-источнике и хранится
отдельно от мониторного значения.

Артефакт содержит `metadata.yaml` и нативный `weights.json`. Метаданные
включают точную схему/хеш, параметры, выбранные train IDs/строки, историю
раундов и итоговую оценку. `checkpoint_dir` сохраняет финальный checkpoint
в `round-XXXXXX/`. Первая версия поддерживает fresh fit; попытка fit загруженной
модели явно отклоняется. Для нового обучения создайте новый экземпляр модели.

v2/v3 сохраняют также рецепт, параметры калибровки и их хеш. Старые артефакты
и ZIP v1 загружаются прежним путём. Весам разных рецептов соответствуют разные
внутренние схемы, поэтому версия выбирается до обучения.

Оценка и сборка submission используют прежние команды:

```sh
UV_PROJECT_ENVIRONMENT=.venv-boosting uv run --locked python -m hft.scripts.validate.validate \
  data.valid_mask=data/valid_mask.parquet \
  outputs.artifact=artifacts/boosting-v1 outputs.report=outputs/boosting-v1-valid.json
UV_PROJECT_ENVIRONMENT=.venv-boosting uv run --locked python -m hft.scripts.build_submission.build_submission \
  outputs.artifact=artifacts/boosting-v1 outputs.submission=outputs/boosting-v1.zip
```

ZIP содержит `solution.py`, `model.onnx` и `deployment.json`. Самодостаточный
NumPy-генератор признаков включается из того же исходника, что используется
локально; деревья выполняет ONNX Runtime на одном CPU-потоке. XGBoost,
PyTorch и пакет hft в проверяющей системе этому ZIP не нужны. Сборщик
проверяет warmup, сброс истории, повторяемость, совпадение с нативной моделью
и размер ZIP до 20 MB. Изолированная проверка не доказывает время полного
скрытого теста.

## GRU v3: калибровка baseline

`models/gru@model=v3` загружает готовый `baseline.onnx`. Команда `calibrate`
подбирает отдельные коэффициенты `a` и `b` для каждого таргета и сохраняет
исходные веса вместе с ними в `weights.onnx` и `metadata.yaml`.

```sh
uv run python -m hft.scripts.workflows calibrate \
  data.valid_mask=data/valid_mask.parquet \
  outputs.artifact=outputs/gru-v3/artifact \
  outputs.report=outputs/gru-v3/report.json \
  calibration.cache=outputs/gru-v3/cache
```

Путь к исходным весам задаётся через `model.source`. Настройки калибровки
находятся в `src/hft/configs/calibration/default.yaml`. Все пути разрешаются относительно
`--project-root`; по умолчанию это текущий каталог.

Батчи validation детерминированно делятся пополам по BLAKE2b с seed 20261105.
Discovery используется для взвешенной аффинной регрессии по официальной маске,
verification — для сравнения исходного и откалиброванного прогноза.
Коэффициенты хранятся в float32 и применяются как умножение, затем сложение.
Отчёт содержит оба WP, t0/t1, списки батчей, SHA-256 входных файлов, время и RAM.
Этот validation ранее использовался в экспериментах проекта.

Повтор той же команды возобновляет расчёт по завершённым батчам. Кеш привязан
к содержимому весов, данных, маски и протоколу; verification дополнительно
учитывает коэффициенты. Изменённый эксперимент сохраняйте в новый путь
артефакта и отчёта. Файл `manifest.json` и статистики в кеше описывают запуск.

Сборка использует общий API `build_submission(artifact, output, project_root=...)`
или `python -m hft.scripts.build_submission.build_submission` с путями в конфиге. ZIP хранит
исходный ONNX, deployment7 и автономный runtime с постоянными CPU-буферами.
Для добавления в реестр используется обычная команда `registry register`
с `--model-ref models/gru/v3`; тип native-артефакта — `onnx`.

## GRU v4: обучение с нуля

Пресет `models/gru@model=v4` использует GRU128×2 с линейным выходом на две
цели, как база семейства. Обозначение v4 связывает эту архитектуру с
экспериментом обучения собственных весов. Сохранённый экземпляр:
`model_registry/models/gru-v4-weighted-mse-20261106/`; его `metadata.yaml`
содержит фактический конфиг, происхождение весов и проверки, а папка submissions
содержит готовый ZIP. Загрузить веса можно через
`hft.models.load_model(Path("model_registry/models/gru-v4-weighted-mse-20261106"))`.

Рецепт выбранных весов: weighted MSE, seed 42, группа 32 батча, чанк 256,
AdamW, LR 0.001 до checkpoint 9216, затем новый AdamW с LR 0.0001 и
20480 обучающих батчей. Выборка — все 10607 батчей train.parquet.
После полной первой эпохи фазы дообучения состояние AdamW и RNG восстановлено
для продолжения; выбран checkpoint в конце второй эпохи этой фазы.
Артефакт для инференса сохраняет веса и метаданные; для продолжения с состоянием
оптимизатора нужен исходный epoch-end checkpoint.

Checkpoint выбран по фиксированной mini-validation из 50 батчей.
Локальный WP без калибровки на 937 проверочных батчах — 0.66966670;
после калибровки на других 936 батчах — 0.66916102. Поэтому сохраняется raw.
Эта validation уже использовалась в экспериментах. Полный score ONNX и
время/память в тестовой системе требуют отдельной проверки.

Пресет v4 выбирает архитектуру; он не подставляет обученные веса и не меняет
настройки обучения. Weighted MSE для этого эксперимента реализован в локальном
снимке `outputs/gru-128x2-weighted-mse-finetune-lr1e4-e3-cuda-20261106/source_snapshot/hft/`;
конфиг запуска и train.py находятся рядом. Для воспроизведения используйте
этот снимок и сохранённые launch-config.yaml исходного обучения и дообучения.
