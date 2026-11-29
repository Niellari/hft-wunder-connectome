"""Verify delivered trained artifacts on Python3.11 and summarize measured results."""
import importlib.util
import json
import platform
from pathlib import Path
import sys
import zipfile

import numpy as np
import onnxruntime as ort
import torch

from hft.models import load_model
from hft.utils import DataPoint

ROOT = Path(__file__).resolve().parent


def main():
    features = np.load(ROOT/'features.npy')
    manifest = json.loads((ROOT/'manifest.json').read_text())
    parity = {}
    for label, version in [('baseline','v3'),('v4','v4'),('v5','v5')]:
        model = load_model(ROOT/'artifacts'/version)
        spec = importlib.util.spec_from_file_location('delivered_'+version, ROOT/label/'solution.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        runtime = module.PredictionModel()
        error = 0.
        for batch, rows in enumerate(features[:,:256]):
            predictor = model.create_predictor()
            for step,row in enumerate(rows):
                expected = predictor.predict_step(row)
                actual = runtime.predict(DataPoint(100+batch,step,step>=99,row))
                if step>=99:
                    np.testing.assert_allclose(actual,expected,rtol=1e-4,atol=1e-5)
                    error = max(error,float(np.max(np.abs(actual-expected))))
                for value,state in zip(runtime.states,predictor.state,strict=True):
                    np.testing.assert_allclose(value,state.numpy(),rtol=1e-4,atol=1e-5)
        with zipfile.ZipFile(ROOT/f'{version}.zip') as archive:
            assert archive.testzip() is None
            assert set(archive.namelist()) == {'solution.py','model.onnx','deployment.json'}
        parity[version] = dict(passed=True,real_events=1280,max_output_absolute_error=error,all_states_compared=True)
    pairs=json.loads((ROOT/'pairs_results.json').read_text())
    memory=json.loads((ROOT/'memory_results.json').read_text())
    by_memory={row['variant']:row for row in memory}
    rows=[]
    for value in pairs:
        label=value['variant']
        probe=by_memory[label]
        rows.append(dict(version=label,
            baseline_us=value['baseline_median_us_per_event'],candidate_us=value['candidate_median_us_per_event'],
            paired_slowdown_pct=100*(value['median_ratio']-1),
            paired_slowdown_range_pct=[100*(value['min_ratio']-1),100*(value['max_ratio']-1)],
            process_rss_mib=probe['rss_after_bytes']/2**20,
            rss_delta_mib=(probe['rss_after_bytes']-by_memory['baseline']['rss_after_bytes'])/2**20,
            added_numpy_buffer_bytes=probe['callback_numpy_buffer_bytes']-by_memory['baseline']['callback_numpy_buffer_bytes'],
            zip_bytes=manifest['models'][label]['report']['size_bytes']))
    result=dict(manifest=manifest,inference_environment=dict(python=sys.version,platform=platform.platform(),
        numpy=np.__version__,onnxruntime=ort.__version__,torch=torch.__version__),
        protocol=dict(full_batches=5,events_per_pass=100000,paired_repeats=5,warmup_events=1000,
            timing='Complete callback, DataPoint construction and output storage; feature generation inside ONNX; preloaded data; alternating order; one logical CPU; ORT/BLAS threads1',
            memory='One fresh process per variant; RSS after warmup and full pass, includes 42.7MiB input array and libraries. Small RSS deltas noisy; peak RSS unused.'),
        tests=dict(python311='278 passed,177 exporter warnings',python314='277 passed,1 Hydra/argparse CLI incompatibility',
            review='No Critical/Important findings; two optional regression-fixture improvements deferred'),
        delivered_artifact_parity_python311=parity,results=rows,
        baseline_rss_mib=by_memory['baseline']['rss_after_bytes']/2**20,
        limitations=['One real train batch only, no quality evaluation',
            'Local Ryzen5 5600H; full competition server time not verified',
            'v5 timing varies across repeats; all five slower than paired v3',
            'Python3.11 inference/export tested; Python3.14 Hydra CLI incompatible in original environment'])
    (ROOT/'results.json').write_text(json.dumps(result,indent=2))
    text='''# DeepLOB v4/v5: реализация и локальные измерения

Дата: 2026-11-05. Исходники в AK_research; без commit/push.

## Что проверено

- v4/v5:48/94 производных, MLP32→16 перед LSTM; исходный вход112.
- Независимый NumPy-oracle побитово совпал со всеми производными на100000 реальных событий.
-278тестов прошли на Python3.11;177предупреждений экспортёра ONNX.
- Переданные артефакты после одного реального train-батча43601 проверены на Python3.11:
  предсказания и все состояния против PyTorch на1280реальных событий каждой модели.
- Прежние v1/v2/v3 отдельно сравнены с исходным HEAD: ключи весов, выходы и состояния совпали побитово.
- В первом полном запуске на Python3.14 CLI-тест выявил несовместимость Hydra/argparse.
  Исправлено окружение, продуктовый CLI не менялся. Исходные логи сохранены.

## Время

Пять полных реальных батчей из valid.parquet,100000событий/проход,
ID256678,751005,1200028,1892371,1990332. Один логический CPU и один поток ORT/BLAS.
1000событий прогрева, пять парных повторов на каждую новую модель, чередование
порядка. Измеряется полный callback, создание DataPoint и запись выхода;
чтение данных/создание модели вне основного таймера. Тесты во время замеров не запускались.

| Вариант | Парный v3, мкс/событие | Новая модель, мкс/событие | Медианное парное замедление | Диапазон замедления |
|---|---:|---:|---:|---:|
'''
    for row in rows:
        low,high=row['paired_slowdown_range_pct']
        text+=f"| {row['version']} | {row['baseline_us']:.2f} | {row['candidate_us']:.2f} | +{row['paired_slowdown_pct']:.2f}% | +{low:.2f}…+{high:.2f}% |\n"
    text+='''
v5 имеет заметный разброс, включая один медленный повтор. Причина вариации
отдельно не установлена; все пять пар показывают замедление. По этим измерениям
нельзя обещать прохождение часового лимита. Сообщённые пользователем50минут v2
не являются замером v3 и не используются для прямой экстраполяции этих процентов.

## Память

'''
    text+=f"RSS v3: {result['baseline_rss_mib']:.2f}MiB. Включает массив признаков42.7MiB и библиотеки.\n\n"
    for row in rows:
        text+=f"- {row['version']}: RSS{row['process_rss_mib']:.2f}MiB (дельта{row['rss_delta_mib']:+.2f}MiB); новые постоянные NumPy-буферы{row['added_numpy_buffer_bytes']}байт; ZIP{row['zip_bytes']}байт.\n"
    text+='''
Малые RSS-различия — один замер, их нельзя считать точной ценой архитектуры.
Буферы истории измерены отдельно; больший v5 может иметь меньший RSS в разовом замере.

## Артефакты и воспроизведение

`v3.zip`, `v4.zip`, `v5.zip` — технические smoke-модели; `artifacts/v*` содержит
weights.pt и metadata.yaml. Полного обучения и сравнения validation WP нет.
`manifest.json` содержит схемы, хеши ONNX/весов и источник данных.
`results.json` содержит сводку, parity и версии; сырые повторы — *_pairs.json.

Окружение: /home/andrey/.cache/connectome-v4-py311; версии в environment-py311.txt.
Из корня репозитория, после установки проекта и зависимостей в Python3.11:

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
uv run --no-project --python /home/andrey/.cache/connectome-v4-py311/bin/python python outputs/deeplob-v4-v5-implementation/benchmark.py --mode memory
uv run --no-project --python /home/andrey/.cache/connectome-v4-py311/bin/python python outputs/deeplob-v4-v5-implementation/benchmark.py --mode pairs
```

Нужны существующие экспортированные каталоги baseline/v4/v5 и features.npy.
Повтор подготовки: prepare.py, который создаёт новые артефакты и не перезаписывает
существующие веса/ZIP; для повторного fit выберите отдельный новый каталог.

## Ревью и решения

Существенных дефектов независимый reviewer не нашёл. Отложены два предложения:
замороженная проверка точного порядка признаков и замороженная legacy-fixture
метаданных/ключей весов. Текущие схемы вручную сверены с утверждённым дизайном,
а старые сети дополнительно проверены против фактического HEAD.

Сохранены решения: работа в текущем checkout AK_research без commit/push,
самостоятельное выполнение согласованного дизайна без повторного handoff,
проверка CLI на поддерживаемом Python3.11 вместо расширения задачи правкой Hydra.

## Вывод

Обе архитектуры реализованы и технически проверены. Новая ветка требует
примерно33%/41%дополнительного времени относительно парного v3 в этом локальном
эксперименте. Память невелика, но она не компенсирует стоимость операций графа.
Следующий этап — полноценное сравнение качества при одинаковом обучении и
проверка полного runtime на сервере. До этого преимущество v4/v5 не доказано.
'''
    (ROOT/'README.md').write_text(text)
    print(json.dumps(dict(parity=parity,results=rows),indent=2))


if __name__=='__main__':
    main()
