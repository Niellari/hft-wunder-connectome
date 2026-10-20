# Обучение, оценка и submission

GRU использует `torch.nn.GRU` и выходную голову `Linear(hidden_size, 2)`.
Два слоя и 128 скрытых компонент — параметры v1; v2 использует 64 компоненты.

## Общий контракт

`BaseModel.fit(train_data, val_data=None, training=..., checkpoint_dir=None)` обучает модель и
возвращает её.
`SequenceDataset` читает Parquet по одному полному батчу, не
загружая весь датасет.

`model.predict(data)` возвращает итератор `PredictionBatch`. В каждом элементе
есть один батч в поле `sequence` и `predictions` формы `(20000, 2)`, включая прогрев.
Собирать все предсказания большого датасета в один массив не требуется.

`model.create_predictor()` создаёт независимый снимок весов и памяти.
`predictor.predict_step(features)` принимает `(F,)` и возвращает `(2,)`;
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
Общий `fit_recurrent_batch` создаёт состояние один раз в начале группы,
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

`data.feature_columns` задаёт порядок исходных колонок; `null` использует
схему соревнования. При `model.input_size: null` CLI определяет ширину F
из данных. Для прямого создания можно передать `GRUModel(input_size=F)`.
Артефакт хранит ширину и доступные имена колонок в `input_schema`.
Модель проверяет их при обучении и предсказаниях.

Вычисление производных признаков размещается внутри `forward` сети и входит
в ONNX. Например, сеть может принять 7 признаков, вычислить ещё 2 и подать
в GRU 9; внешний вход predictor и submission остаётся ширины 7. Конкретные
преобразования определяет архитектура модели. Обученная модель принимает
зафиксированную при обучении схему входа.

`training.batch_size: 16` объединяет до 16 батчей для совместного обучения.
При `chunk_length: 512` вход сети имеет форму `[16, 512, F]`; у каждого батча
своё состояние. Один групповой чанк даёт один шаг оптимизатора. Чанк прогрева
без обучаемых строк только обновляет состояние. Последняя группа может быть
меньше. Значение `batch_size: 1` сохраняет обработку по одному батчу.

`log_every_sequences` задаёт порог вывода в батчах. Сообщение появляется после
завершения группы: при группе 16 и интервале 5 — после 16, 32, 48 батчей.
Loss и WP накапливаются по всей группе; clipping учитывается по шагам
оптимизатора. Скорость группового обучения зависит от устройства и размера сети.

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
val_data. Например, при 2500 train-батчах и интервале 1000 mini-validation
выполняется на счётчиках 0, 1000, 2000, а в конце эпохи — обычная validation.

При chunk_length=512 группа из батчей по 20 000 строк даёт 40 шагов AdamW.
Группа заканчивается точно на границе validation: при batch_size=16 после
992 батчей следующая группа содержит 8, после неё выполняется проверка на 1000.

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

После каждой mini-validation и epoch-end validation сохраняются текущие веса
с позицией, конфигурацией и отчётом в `batch-0000001000/` и т. п.
При совпадении событий публикуется одна папка с двумя отчётами. На 100/200
отдельных сохранений нет. Вывод mini-validation виден и при log_every_sequences=0.
Нулевая папка содержит явно помеченные исходные веса без шагов обучения.

В notebook передавайте уже подготовленные train/valid напрямую:

```python
from omegaconf import OmegaConf
from hft.models import TrainingConfig

model.resolved_config = OmegaConf.to_container(cfg, resolve=True)
model.fit(
    train,
    val_data=valid,
    training=TrainingConfig.from_config(cfg.training),
    checkpoint_dir=resolve_path(project_root, cfg.outputs.checkpoints),
)
```

Сохранение позиции требует train SequenceDataset; mini-validation требует
и validation SequenceDataset. Старые fit-вызовы без этих возможностей
продолжают принимать повторно итерируемые списки батчей.

## Продолжение через load

```python
from hft.models import GRUModel, TrainingConfig

model = load_model(checkpoint_path)
model.fit(
    train,
    val_data=valid,
    training=TrainingConfig.from_config(cfg.training),
    checkpoint_dir=project_root / "checkpoints/gru-run-2",
)
```

Checkpoint с `training_state` в `metadata.yaml` автоматически продолжает следующий fit:
веса не инициализируются заново, AdamW создаётся с пустым состоянием.
Оптимизатор и RNG не сохраняются, поэтому точного совпадения с непрерывным
запуском нет. Обычный inference artifact без состояния обучения сохраняет
прежнее поведение: загружается для предсказаний, а fit начинает обучение с нуля.

Позиция соответствует сохранённым весам. Если последнее сохранение после
батча №1000, а сбой на №1347, продолжаем с №1001. Пропущенные признаки
не читаются, hidden нового батча нулевой, прежние validation ID и счётчики
сохраняются. Train/validation-файлы, маски, порядок и лимиты должны совпадать.
Проверяются метаданные файлов и индекс, а не полный хеш содержимого.
Для validation, уже загруженной в список батчей, проверяется хеш значений
признаков, целей и масок; такой список поддерживается при отключённой
mini-validation.

`training.epochs` — общее целевое число эпох, включая уже завершённые.
Для полностью завершённого checkpoint нужно увеличить его, чтобы продолжить.
Разрешено изменить device и каталог выходов; прочие training-параметры
сохраняются. Прежние лучшие epoch-end веса также входят в checkpoint:
ухудшение следующих эпох не теряет старый best.

`training_state` создаётся общим циклом после validation и записывается
в `metadata.yaml` при сохранении checkpoint. В нём находятся позиция следующего
батча, счётчики, конфигурация, ID validation и накопленная статистика.
В обычном артефакте для предсказаний это поле равно `null`.
Продолжение требует прежнего `batch_size` и начинает новую группу с нулевого
состояния. Состояние GRU между чанками не требуется хранить в checkpoint.

Для вызова load через существующий Hydra workflow можно заменить cfg.model:

```yaml
model:
  _target_: hft.models.load_model
  path: checkpoints/gru-run-1/batch-0000001000
```

`_target_` — служебный ключ Hydra: он указывает Python-класс или функцию,
которую вызывает instantiate. Например, `hft.models.load_model` загружает
модель по path. В notebook можно вызвать `load_model(checkpoint_path)` напрямую.
Описание ключа: [Hydra instantiate](https://hydra.cc/docs/advanced/instantiate_objects/overview/).

Workflow разрешает path относительно project_root. Архитектура берётся
из metadata.yaml; поля конструктора
hidden_size/num_layers здесь не нужны. Относительный path поддерживается для
`load` любого подкласса BaseModel и общего `hft.models.load_model`.
Отдельного resume_from и подготовительного helper нет.

В новых YAML отсутствует validation_during_fit: путь data.valid включает
validation, null выключает её. Положительный mini-интервал без val_data —
ошибка. Для прямого fit передавайте val_data=None и интервал 0.
Старый явно переданный конфиг с validation_during_fit=false workflow понимает,
но для новых запусков используйте data.valid=null.

Прежний `data.validation_during_fit` был переключателем: передавать ли
validation в fit при сохранённом пути data.valid. Он позволял временно
обучать без validation и затем отдельно оценить модель на этом же файле.
Он удалён из новых YAML по согласованному упрощению: теперь
`data.valid: data/valid.parquet` включает validation, `data.valid: null`
выключает. Для отдельной оценки после этого нужно снова задать путь valid.

Если старая notebook-ячейка обращается к cfg.data.validation_during_fit,
при следующем запуске замените условие на проверку cfg.data.valid или передайте
val_data явно. Действующий notebook эта задача не меняет и не перезапускает.

`hft.scripts.workflows` соединяет эти операции с CLI и конфигом: разрешает
пути относительно project_root, создаёт SequenceDataset, вызывает
instantiate(cfg.model), fit и save. Например, train_from_config(cfg)
выполняет эти шаги, чтобы команды train/validate не дублировали подготовку.
В notebook можно напрямую вызвать model.fit(...) и evaluate(...).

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
train = SequenceDataset(resolve_path(project_root, cfg.data.train), max_sequences=1,
                        feature_columns=cfg.data.feature_columns)
valid = SequenceDataset(resolve_path(project_root, cfg.data.valid), max_sequences=1,
                        feature_columns=cfg.data.feature_columns)
model = instantiate(cfg.model, input_size=len(train.feature_columns))
model.fit(train, val_data=valid, training=TrainingConfig.from_config(cfg.training))
model.save(resolve_path(project_root, cfg.outputs.artifact))
loaded = load_model(resolve_path(project_root, cfg.outputs.artifact))

# Предсказания одного батча собираются в NumPy.
batch = next(loaded.predict(valid))
predictions = batch.predictions
targets = batch.sequence.targets
report = evaluate(loaded, valid, split="valid", max_sequences=1)
report
```

При повторном эксперименте задавайте новый `outputs.artifact`: существующий
непустой артефакт не перезаписывается. Предсказания не обрезаются; обрезка
до `[-2, 2]` применяется только внутри официальной метрики.
В коротком примере mini-validation явно отключена. Для мониторинга используйте
participant defaults и передайте `checkpoint_dir`, как в примере продолжения выше.

## Обучение и метрика

Обучение использует AdamW и MSE по исходным таргетам. Последовательность
обрабатывается соседними фрагментами `training.chunk_length`. Память между
ними переносится, история градиентов обрывается через detach. Шаги 0–98
влияют на память, но исключаются из loss. Между последовательностями память
сбрасывается. Fresh fit начинает обучение заново с заданным seed;
загруженный checkpoint продолжает его с сохранённой позиции.

Если validation включён, после каждой эпохи рассчитывается глобальная метрика
и восстанавливаются веса лучшей эпохи. Без validation сохраняется последняя.
Артефакт предназначен для инференса: продолжение состояния оптимизатора
и early stopping пока не реализованы.

### Прогресс обучения PyTorch

`training.log_every_sequences=5` выводит строку после каждых пяти полных
батчей: один батч — одна полная последовательность `seq_ix` из 20 000 строк.
Последний неполный интервал тоже выводится. Значение `0`
отключает train-прогресс; validation продолжает выводиться. Настройка работает
и в ноутбуке, и в CLI. Статистика отправляется через Loguru в стандартный
stderr; настраивать logger для обычного запуска не требуется. Собственные
Loguru sinks можно подключить для записи в файл без изменений модели.

Пример формата с условными числами:

```text
epoch=1/5 seq=15 | loss=0.842 wp_t0=0.091000 wp_t1=0.063000 weighted_pearson=0.077000 | grad_norm_max=8.4 clipped=30.0% | elapsed=02:15:30
```

- `seq` — количество обработанных батчей в текущей эпохе,
  а не идентификатор `seq_ix`.
- `loss` — MSE по исходным таргетам за интервал с учётом числа выбранных строк.
- `wp_t0`, `wp_t1`, `weighted_pearson` — метрика с обрезкой до `[-2, 2]`
  по всем строкам `need_prediction` интервала. Корреляции отдельных
  последовательностей не усредняются. Train-статистика использует прогнозы
  из обучения, когда веса меняются, поэтому это диагностика, а не оценка
  одной фиксированной версии модели. Маска `is_scored` применяется к validation.
- `grad_norm_max` — максимальная общая норма градиентов до clipping за интервал.
- `clipped` — процент обновлений весов, на которых градиенты были уменьшены;
  это частота срабатывания clipping, а не величина уменьшения.
- `elapsed` — активное время обучения в формате `HH:MM:SS`, включая
  завершённую валидацию. Оно не сбрасывается между эпохами; продолжение
  восстанавливает накопленное время без простоя после остановки.

Строка `epoch_end` содержит loss и Pearson train за всю эпоху с префиксом `train_`,
а также статистику градиентов за эпоху,
валидационные `valid_wp_t0`, `valid_wp_t1`, `valid_weighted_pearson`, если
validation передан, и `best_epoch`. Для train не требуется дополнительный
проход по данным: хранятся прогнозы только текущей последовательности
и взвешенные моменты интервала и эпохи.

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
чтобы ухудшение дальнейших эпох не потеряло прежний результат.
`metadata.yaml` объединяет тип, архитектуру, полный конфиг, историю, схему входа `input_schema`,
`training_state`, отчёты `validation` и `full_validation`. Оптимизатор и RNG
не сохраняются. Пара файлов публикуется после полной записи во временный каталог.
Поддерживается metadata версии 3 и TrainingState версии 2.

ZIP содержит только `solution.py`, `model.onnx` и `deployment.json`. Модель
экспортируется на один шаг с явным входом hidden; PyTorch и ONNX сравниваются
с допусками float32. Распакованный callback запускается независимо, проверяются
прогрев, сброс памяти, повторяемость и размер до 20 000 000 байт.
В сообщении сборщика есть численная погрешность и скорость проверочного прогона.
Полный скрытый тест и целевая Linux-среда проверяются отдельно.
Для экспорта используется TorchScript-экспортёр PyTorch.
