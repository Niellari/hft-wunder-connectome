"""Aggregate immutable benchmark evidence without changing measured code."""

import hashlib
import json
from pathlib import Path
from statistics import median

root = Path(__file__).resolve().parent
project = root.parent.parent


def read(name):
    return json.loads((root / name).read_text())


b = read("benchmark.json")
manifest = read("manifest.json")
for path, expected in manifest["source_sha256"].items():
    assert hashlib.sha256((project / path).read_bytes()).hexdigest() == expected, path
assert all(p["returncode"] == 0 and p["timeout"] is None for p in read("process-results.json"))
results = {}
for mode in ("eager", "default", "reduce-overhead"):
    memory = read(f"{mode}-memory.json")
    item = dict(median_seconds=b["medians"][mode], repeats_seconds=b["seconds"][mode], **memory)
    if mode != "eager":
        probe = read(f"{mode}-probe.json")
        assert probe["passed"]
        savings = [
            100 * (1 - c / e)
            for c, e in zip(b["seconds"][mode], b["seconds"]["eager"], strict=True)
        ]
        paired = [100 * (1 - g["seconds"][mode] / g["seconds"]["eager"]) for g in b["per_group"]]
        item.update(
            time_reduction_percent=100 * (1 - b["medians"][mode] / b["medians"]["eager"]),
            per_repeat_time_reduction_percent=savings,
            per_group_time_reduction_percent=paired,
            paired_group_median_percent=median(paired),
            first_call_seconds=probe["first_call_seconds"],
            feature_only_speedup=probe["feature_seconds"]["eager"] / probe["feature_seconds"][mode],
            probe_max_errors=probe["max_errors"],
        )
    results[mode] = item
(root / "results.json").write_text(json.dumps(results, indent=2))
rows = []
for mode, item in results.items():
    gain = "—" if mode == "eager" else f"{item['time_reduction_percent']:.2f}%"
    cold = "—" if mode == "eager" else f"{item['first_call_seconds']:.2f} с"
    rows.append(
        f"| {mode} | {item['median_seconds']:.3f} с | {gain} | {cold} | "
        f"{item['peak_allocated_mib']:.2f} / {item['peak_reserved_mib']:.0f} MiB |"
    )
report = """# torch.compile для ветки признаков DeepLOB v4

RTX 3050 Laptop 4 GB, PyTorch 2.14.1+cu126, Triton 3.8.0, FP32 без TF32,
четыре CPU-потока. Исходные веса малого v4 на 32 батчах, две эпохи.
Текущий eager уже содержит гибридную векторизацию. Компилируется только
`_features_chunk` для B32/T256/input112; хвосты T32 и B15 остаются eager,
T1 сохраняет streaming-путь. Общий пайплайн и конфиги не менялись.

160 полных реальных батчей, 3 200 000 событий на проход каждого варианта,
три повтора. Одинаковые начальные веса и новый AdamW перед каждым повтором;
порядок трёх вариантов вращается после каждой группы из 32 батчей.
Тайминг включает fit_recurrent_batch, forward/backward, FP64 clipping, AdamW,
статистику и копирование предсказаний на CPU. Исключены Parquet, прогрев,
компиляция, внешний Weighted Pearson, checkpoint и validation.

| Вариант | Время на 3,2 млн событий | Сокращение | Первый вызов | GPU allocated / reserved |
|---|---:|---:|---:|---:|
""" + "\n".join(rows)
report += """\n\nПамять измерена дополнительно: каждый вариант в отдельном процессе, одна модель,
AdamW, после прогрева, на одной полной группе 640 000 событий. Учтены живые
CUDA Graph pools; CUDA context, драйвер и память рабочего стола сюда не входят.
Замеры памяти основного benchmark.json держат все модели вместе и для сравнения
расхода отдельных вариантов непригодны.\n"""
for mode in ("default", "reduce-overhead"):
    r = results[mode]
    report += (
        f"\n**{mode}:** сокращение времени по повторам: "
        + ", ".join(f"{v:.2f}%" for v in r["per_repeat_time_reduction_percent"])
        + f". Изолированный расчёт признаков быстрее в {r['feature_only_speedup']:.2f} раза.\n"
    )
report += """
Выигрыш полного шага небольшой и нестабильный: один повтор почти не показывает
ускорения, reduce-overhead в нём немного медленнее eager. Три повтора на одной
машине дают предварительный ориентир, а не точный прогноз всей эпохи.
Компиляция одной ветки не ускоряет остальные операции сети, оптимизатор,
чтение данных и CPU-валидацию. Проценты нельзя переносить на весь workflow.
По этим результатам настройку в основной конфиг пока не добавляем.

Оба режима прошли численные проверки признаков, истории, предсказаний,
градиентов и параметров после трёх шагов AdamW. Максимальная ошибка признаков
2.384e-7, состояния 1.192e-7, градиентов 1.490e-8, параметров 6.706e-8.
Проверена сохранность результатов после повторных replay, хвосты и T1,
ключи state_dict. Побитовая идентичность обучения не заявляется.
За длинный benchmark траектории обучения разошлись: max prediction difference
0.01512 (default) и 0.02388 (reduce-overhead); это не оценка качества.
Для оценки качества нужно отдельное полноценное обучение и validation.

Fullgraph=True, один граф на режим; в общем benchmark два графа, без новых
специализаций на хвостах. Reduce-overhead действительно записал CUDA Graphs.
Две копии выходов вне графа сохраняют историю и вход MLP после следующего replay;
их стоимость включена в тайминг. Compile не меняет ONNX submission и не даёт
из этого эксперимента оснований обещать ускорение одиночного инференса.

Все три основных worker завершились с кодом 0, без таймаутов. Хеши измеряемого
скрипта и двух core-модулей сверены с manifest.json после завершения.
Детальные результаты: results.json, benchmark.json, *-probe.json,
*-memory.json; параметры и воспроизведение: config.yaml и README.md.
"""
(root / "REPORT.md").write_text(report)
print(json.dumps(results, indent=2))
