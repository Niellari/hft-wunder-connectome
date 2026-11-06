# Alfa Connectome

Репозиторий воспроизводимых исследований и моделей для Alfa Connectome. Один батч — одна независимая `seq_ix` длиной до 20 000 строк; состояние и причинная история сбрасываются между батчами.

## Структура

- [`src/hft`](src/hft) — единственная реализация данных, метрики, признаков, моделей, обучения и submission.
- [`experiments`](experiments/README.md) — по одному каталогу на исследование и общий [`runs.jsonl`](experiments/runs.jsonl).
- [`models`](models/README.md) — короткая карта реализованных семейств и готовых конфигураций. Тяжёлые веса в Git не хранятся.
- [`tests`](tests) — проверки причинности, обучения, сохранения и автономного inference.

## Главные результаты

Абсолютные значения разных протоколов нельзя сравнивать. Старые 32 dev-батча многократно использовались при разработке; полный validation разделён стабильным хешем на discovery и verification.

| Протокол | Вариант | Global WP |
| --- | --- | ---: |
| полный validation, verification 937 батчей | ONNX после discovery-калибровки | 0.672204 |
| полный validation, verification 937 батчей | ONNX + полный A-192 | **0.673327** |
| старые 32 dev-батча | weighted A-192, 600 деревьев | 0.433868 |
| старые 16 verification-батчей | weighted A-192, 600 деревьев | 0.451953 |
| старые 16 verification-батчей | cross-target stacker ONNX + A-192 | **0.507076** |
| A/B-36, XGBoost replica 3 | B-252 | 0.414313 |

На полном validation основной прирост дала калибровка ONNX. Добавление A-192 дало ещё +0.001123, но точный построчный one-CPU benchmark оказался в 7.31 раза медленнее ONNX. При жёстком лимите текущий практический выбор — калиброванный ONNX без XGBoost. Подробности: [`joint-inference`](experiments/joint-inference/README.md).

## Что реализовано

- общий `BaseModel`, causal GRU и DeepLOB v1–v6;
- XGBoost A-192, B-252 и MICRO4 B, обычный и competition-weighted objective;
- причинные F2/MICRO и 36 семейств A/B-признаков;
- checkpoint, продолжение обучения, ONNX export и автономная проверка ZIP;
- Global Weighted Pearson по официальной маске и глобальному объединению строк.

Исследовательские кандидаты: нативное ускорение деревьев, weighted B-252, residual-ensemble ONNX + boosting и непрерывные фазовые признаки. Они не считаются готовым улучшением до проверки на новом holdout и полного online benchmark.

## Быстрый запуск

```sh
uv sync --locked
uv run pytest -q
uv run python -m hft.scripts.train.train data.max_sequences=1
uv run python -m hft.scripts.validate.validate data.max_sequences=1
```

Точная метрика и маска описаны в [`METRIC.md`](METRIC.md), модельные команды — в [`docs/model_workflows.md`](docs/model_workflows.md).
