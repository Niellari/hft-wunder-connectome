# Реестр моделей

Откройте [дашборд](index.html) после получения репозитория. Он работает без
сервера и интернета. Веса зарегистрированных моделей хранятся в обычном Git.
Каждая папка `models/<instance_id>/` содержит `metadata.yaml` и веса: либо
`weights.pt`, `weights.json` для XGBoost, либо исходный submission ZIP с `model.onnx` внутри.

## Регистрация

Запускайте команды из корня проекта в окружении `uv sync --locked`.
Для диалога с агентом используйте `$register-model-result` или запрос
«добавь результат этой модели в дашборд» с ID модели и показателями.
Проектный навык находится в `.agents/skills/register-model-result/SKILL.md`.

Для нового экземпляра подготовьте YAML-запрос с доступным локальным или
тестовым результатом. Например, для локальной оценки:

```yaml
instance_id: deeplob-v3-run-001
model_ref: models/deeplob/v3
author: researcher
label: DeepLOB v3 — первый эксперимент
training_commit: null
evaluation:
  evaluation_id: local-001
  source: local
  score: 0.42
  execution_seconds: 120.0
  peak_ram_mb: 350.0
  protocol: valid-full-v1
  dataset: valid.parquet; все батчи; need_prediction AND is_scored
  environment: CPU model; 1 thread; ONNX Runtime version
  timing_scope: inference_total
  measured_at: '2026-11-05T12:00:00+03:00'
  note: Описание фактических условий измерения
```

Значения примера иллюстративные; замените их фактическими. Для GRU используйте
`models/gru/v1` или `models/gru/v2`. Для DeepLOB укажите нужный существующий
пресет. Фактические параметры с overrides берутся из метаданных артефакта.
В `--artifact` передайте каталог с сохранёнными ядром весами и метаданными
или готовый ZIP с `solution.py`, `model.onnx` и `deployment.json`.
PyTorch-checkpoint для регистрации ZIP не требуется.

```sh
uv run python -m hft.scripts.workflows registry register \
  --artifact artifacts/deeplob-v3-run-001 --request /path/to/request.yaml
```

Команда проверяет загрузку модели, семейство пресета и checksum, копирует
артефакт и пересобирает дашборд. Исходный каталог сохраняется. Новые веса
регистрируйте под новым ID; повторная проверка тех же весов использует прежний.
ID содержат строчные латинские буквы, цифры и дефисы.


Готовый submission можно зарегистрировать сразу по результату тестовой системы:

```sh
uv run python -m hft.scripts.workflows registry register \
  --artifact /path/to/submission.zip --id deeplob-v2-run-001 \
  --model-ref models/deeplob/v2 --author user --evaluation-id test-001 \
  --source test_system --score 0.59974 --execution-seconds 3000
```

Архив копируется без изменения байтов. Проверяются состав, синтаксис
`solution.py`, граф ONNX, входы/выходы и состояния из deployment. Python-код
архива при импорте не выполняется. Эта проверка не воспроизводит скрытый тест.
Веса ONNX доступны в сохранённом ZIP. Обучающий конфиг и локальный score
остаются неизвестными, если их нет; это не препятствует регистрации.

## Добавление результата

```sh
uv run python -m hft.scripts.workflows registry evaluate \
  --id deeplob-v3-run-001 --evaluation-id test-001 \
  --source test_system --score 0.44 --execution-seconds 125 \
  --peak-ram 360 --ram-unit MB --author researcher
```

Можно сначала сообщить только score, а позже дополнить этот же результат:

```sh
uv run python -m hft.scripts.workflows registry evaluate \
  --id deeplob-v3-run-001 --evaluation-id test-001 \
  --mode supplement --reason 'Тестовая система сообщила пиковую RAM' \
  --peak-ram 100 --ram-unit MiB
```

При исправлении заполненного значения используйте `--mode correct --reason ...`.
Все ревизии остаются в истории. Новому запуску соответствует новый evaluation ID.
Повторение неизменного запроса с тем же ID не создаёт дубликатов.
`--request` также работает для evaluate: YAML содержит `instance_id`,
необязательный `author` и словарь `evaluation`.

## Импорт отчёта и submission

Отчёт `hft` импортируется как локальная оценка с областью `evaluation_total`:

```sh
uv run python -m hft.scripts.workflows registry evaluate \
  --id deeplob-v3-run-001 --evaluation-id local-002 \
  --report outputs/validation.json --protocol valid-full-v1 \
  --dataset 'valid.parquet; все батчи; официальная маска'
```

Время из отчёта включает чтение данных, предсказания и подсчёт метрики.
RAM из этого отчёта не определяется. Прямые данные пользователя помечаются
`user_reported`, импортированные показатели — `imported_report`.
Если RAM сообщается отдельно от импортированного score, происхождение
сохраняется для каждого показателя, а проверка помечается как смешанная.
При наличии пути `artifact` в отчёте команда сверяет его веса и метаданные
с выбранным экземпляром реестра.

Сохраните отправленный ZIP и свяжите его с результатом:

```sh
uv run python -m hft.scripts.workflows registry submission \
  --id deeplob-v3-run-001 --file outputs/submission.zip \
  --submission-id submission-001 --author researcher
uv run python -m hft.scripts.workflows registry evaluate \
  --id deeplob-v3-run-001 --evaluation-id test-001 --mode supplement \
  --submission-id submission-001 --reason 'Добавлен архив этой отправки'
```

При отсутствии ZIP тестовый результат доступен с соответствующей отметкой.
Контрольная сумма ZIP подтверждает его неизменность; соответствие отправки
экземпляру модели устанавливается по данным пользователя.

## Объём обучения

В таблице показаны «Обучающих батчей» и «Эпох», в карточке — число строк,
описание выборки и примечание. Сводка хранится в `registry.training_summary`
того же `metadata.yaml`. Команда добавляет или уточняет известные сведения:

```sh
uv run python -m hft.scripts.workflows registry training \
  --id deeplob-v4-train-20261105 --batches 32 --epochs 2 --rows 640000 \
  --dataset 'data/train.parquet; sample seed 42' \
  --note 'Выборка повторно используется в каждой эпохе' --author user
```

`--batches` — число уникальных батчей обучающей выборки, `--epochs` — число
завершённых эпох для сохранённых весов, `--rows` — число строк этой выборки.
Неуказанные поля сохраняют прежние значения. Например, 32 батча в двух эпохах
означают выборку из 32 батчей. Планируемое число эпох из training-конфига
само по себе не подтверждает завершённое обучение. Используйте историю,
метаданные и описание фактического запуска; неизвестное оставляйте пустым.
При регистрации ZIP сводку можно добавить этой же командой после register.

## Показатели и сравнение

- `score`, `t0`, `t1`: Global WP и корреляции по целям, от −1 до 1.
- `execution_seconds`: длительность запуска в секундах.
- `peak_ram_mb`: пиковая RAM в десятичных МБ. CLI принимает `--ram-unit MiB`
  и переводит значение: 100 MiB = 104.8576 MB.
- `timing_scope`: `evaluation_total`, `inference_total` или `test_system_reported`.
- `protocol`, `dataset`, `environment`: описание данных и условий сравнения.
- `measured_at`: дата измерения; дата внесения записывается автоматически.
- `external_reference`, `note`: ссылка/ID результата и дополнительные сведения.

Неизвестные поля остаются пустыми. Графики требуют выбрать одинаковый протокол,
среду и область замера. Таблица показывает последние соответствующие проверки,
а раскрытая карточка — всю историю. Размер весов показывается отдельно от RAM.

## Целостность и Git

```sh
uv run python -m hft.scripts.workflows registry validate
uv run python -m hft.scripts.workflows registry build
```

Проверка выявляет изменённые веса, метаданные артефакта, неизвестные модели,
некорректные показатели и нарушенные связи. При ошибке старый HTML сохраняется.
Если запись уже сохранена, но HTML не собрался, устраните ошибку и выполните build.
Блокировка `.registry.lock` защищает от одновременных команд; если процесс
аварийно завершился, перед удалением оставшегося lock убедитесь, что писатель
больше не работает.

Добавляйте в Git только выбранную папку экземпляра и обновлённый `index.html`.
Регистрация не делает commit/push. Общие изменения передаются через ветку и PR
по правилам проекта. Каждый файл должен быть меньше 100 MiB; команда проверяет
этот предел. После разрешения конфликтов metadata выполните validate и build.
Исходные данные и промежуточные checkpoints сохраняются вне реестра.

Нативные XGBoost-артефакты используют семейство `boosting`, пресеты
`models/boosting/v1`, `v2`, `v3` и `weights.json`. Их загрузку и операции реестра с ними
запускайте из Python 3.12 окружения бустинга. В training summary записывайте
фактические `batches`/`rows`, а число boosting rounds — в `note`.
