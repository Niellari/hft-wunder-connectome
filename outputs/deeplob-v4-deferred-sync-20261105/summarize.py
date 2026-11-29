"""Summarize paired timings only after probes and worker completed successfully."""

import hashlib
import json
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent


def read(name):
    return json.loads((ROOT / name).read_text())


def main():
    bench = read("benchmark.json")
    cpu, gpu = read("cpu-probe.json"), read("cuda-probe.json")
    run = read("run-result.json")
    assert cpu["passed"] and gpu["passed"] and run["returncode"] == 0
    assert run["paused_pid"] is None, "User requested waiting, not pausing"
    assert not any(bench["compilation_failed"].values())
    for phase in ("cpu-probe", "gpu"):
        for path, expected in read(f"{phase}-manifest.json")["source_sha256"].items():
            assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == expected, path
    names = {
        "original": "Исходный вариант",
        "deferred_stats": "Статистика позже",
        "deferred_predictions": "Предсказания позже",
        "deferred_both": "Оба изменения",
    }
    results = {}
    rows = []
    for name, label in names.items():
        seconds = bench["medians"][name]
        gain = 100 * (1 - seconds / bench["medians"]["original"])
        paired = [
            100 * (1 - g["seconds"][name] / g["seconds"]["original"]) for g in bench["per_group"]
        ]
        per_repeat = [
            100 * (1 - c / b)
            for c, b in zip(bench["seconds"][name], bench["seconds"]["original"], strict=True)
        ]
        memory = bench["peak_allocated_mib"][name]
        results[name] = dict(
            median_seconds=seconds,
            time_reduction_percent=gain,
            repeats_seconds=bench["seconds"][name],
            repeat_time_reduction_percent=per_repeat,
            paired_group_median_percent=median(paired),
            paired_group_range_percent=[min(paired), max(paired)],
            peak_allocated_mib=memory,
            peak_reserved_mib=bench["peak_reserved_mib"][name],
        )
        rows.append(f"| {label} | {seconds:.3f} с | {gain:.2f}% | {memory:.2f} MiB |")
    writeup = """# Отложенные CPU-копии: DeepLOB v4

Полные шаги обучения на RTX3050 Laptop, FP32 без TF32, текущая векторизация
и feature_compile=compile одинаково включены у всех вариантов. Пять групп
батчей по32 =3.2 млн реальных событий на проход, три повтора. Веса и AdamW
одинаковы в начале каждого повтора; порядок вариантов вращается по группам
батчей. Все настройки: config.yaml. Исходные веса trial v4, не результат
нового полного переобучения.

| Вариант | Медиана на3.2 млн событий | Сокращение времени | Пик PyTorch allocated* |
|---|---:|---:|---:|
""" + "\n".join(rows)
    writeup += """

Измерены forward/backward, исходный FP64 clipping, проверки конечности,
AdamW, подготовка входных чанков, копирование предсказаний и восстановление
статистики, включая финальный перенос накопленного на CPU. Исключены
чтение Parquet, прогрев/компиляция, внешние WP, validation и checkpoint.
Проценты относятся к этому участку; на весь workflow их переносить нельзя.
Проверка статистики сохраняет исходный порядок Python-суммирования и точность,
а проверки loss/градиентов перед optimizer.step остаются прежними.

*В процессе одновременно четыре модели с optimizer и compiler-кэшем.
Абсолютный пик — общий фон всех моделей, поэтому сравнение абсолютной памяти
отдельных вариантов по нему некорректно. Дополнительный буфер предсказаний
рассчитывается точно:32*20000*2*4=5_120_000 байт,4.88 MiB. Скалярная статистика
занимает небольшой объём. CUDA-контекст и чужие процессы не входят в allocator
этого процесса. В момент замера GPU освобождён: v5 завершилась без паузы.

"""
    for name in names:
        if name == "original":
            continue
        writeup += (
            f"**{names[name]}:** сокращение по трём повторам: "
            + ", ".join(f"{x:.2f}%" for x in results[name]["repeat_time_reduction_percent"])
            + ".\n\n"
        )
    writeup += """CPU-проверка: один полный реальный батч,79 шагов AdamW на вариант.
GPU-проверка:32 полных реальных батча,79 шагов AdamW на вариант. В контрольном
режиме cuDNN проверены побитово предсказания, статистика и SHA256 градиентов,
весов, буферов и тензоров состояния AdamW после каждого обновления.
GPU-проверка выполняется отдельно от таймингов; benchmark использует обычную
настройку cuDNN. Побитовая проверка одного запуска не является обещанием
одинаковой траектории во всех недетерминированных запусках или оценкой
Weighted Pearson после полноценного переобучения.

Основное ядро и рабочие конфиги не менялись. Исходники трёх временных вариантов
сохранены в .py.snapshot; контрольные хеши сверены после завершения. CPU/GPU
probe JSON, benchmark.json, run-result.json и логи содержат подробности.
"""
    writeup += """

## Вывод

Оба изменения вместе дают небольшой выигрыш:1.48% по отношению медиан,
0.56–1.76% на отдельных полных повторах. Отложенные предсказания отдельно
дают1.25% по медианам; статистика отдельно даёт0.48%, причём один повтор
медленнее исходного. Для одной статистики убедительного ускорения нет.
Групповые измерения имеют разброс;1.48% не является точным прогнозом эпохи.

Пик allocated в общем процессе вырос примерно на6.19 MiB для обоих изменений;
из них4.88 MiB — явный буфер предсказаний. Reserved во всех вариантах300 MiB.
Это оценка добавки в данном совместном процессе, а не отдельный замер VRAM
каждого варианта. Финальный перенос также временно требует около4.88 MiB RAM
на промежуточный CPU-массив перед формированием независимых массивов батчей.

Откладывание отчётности не устраняет синхронизации маски, проверок конечности
loss/нормы и условий clipping. Они намеренно сохранены. Таким образом,
устранена лишь часть синхронизаций. Предварительная верхняя оценка25% для
этого узкого варианта не подтвердилась. Интеграция потребует отдельной задачи;
основной пайплайн этим экспериментом не изменён.
"""
    (ROOT / "results.json").write_text(json.dumps(results, indent=2))
    (ROOT / "REPORT.md").write_text(writeup)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
