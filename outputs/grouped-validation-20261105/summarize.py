"""Validate completed spike evidence and produce a compact report."""

import hashlib
import json
from pathlib import Path

RUN = Path(__file__).resolve().parent
status = json.loads((RUN / "status.json").read_text())
assert status["phase"] == "complete", status
results = json.loads((RUN / "results.json").read_text())
sample = json.loads((RUN / "sample.json").read_text())
assert sample["batches"] == 129 and sample["events"] == 2_580_000
for path, digest in json.loads((RUN / "source-manifest.json").read_text()).items():
    assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest, path
lines = [
    "# Групповая валидация DeepLOB v4/v5",
    "",
    (
        "Проверка на 129 полных реальных validation-батчах (2,58 млн событий), "
        "одинаковая фиксированная выборка и обученные веса после первой полной "
        "эпохи. Чанк 512, FP32, TF32 off, eager. Это выборка validation, не весь "
        "validation split."
    ),
    "",
    (
        "Три замера после прогрева, порядок вариантов меняется. Время включает "
        "штатный evaluate_validation: копии сети, чтение Parquet, проверки, "
        "подготовку входов, GPU-расчёт, CPU-перенос и глобальный WP. Файловый кэш "
        "ОС прогрет. Baseline — исходный model.predict."
    ),
    "",
    (
        "| Модель | Группа | Медиана, с | Ускорение, раз | Сокращение времени | Пик "
        "allocated VRAM, MiB | Пик reserved, MiB |"
    ),
    "|---|---:|---:|---:|---:|---:|---:|",
]
summary = {}
for name, result in results.items():
    proof, timing = result["correctness"], result["benchmark"]
    assert proof["passed"] and proof["weights_mode_rng_preserved"]
    assert proof["reordered_streams_passed"]
    assert proof["groups"]["1"]["exact_predictions"]
    baseline = timing["median_seconds"]["0"]
    rows = {}
    for size, samples in timing["records"].items():
        assert len(samples) == 3
        for sample_result in samples:
            report = sample_result["report"]
            assert report["blocks"] == 129
            assert report["validation_seq_ids"] == sample["ids"]
            assert report["selected_rows"] == proof["reference_metric"]["selected_rows"]
            assert (
                abs(report["weighted_pearson"] - proof["reference_metric"]["weighted_pearson"])
                <= 1e-6
            )
        seconds = timing["median_seconds"][size]
        allocated = max(row["peak_allocated_mib"] for row in samples)
        reserved = max(row["peak_reserved_mib"] for row in samples)
        reduction = timing["reduction_percent"][size]
        rows[size] = dict(
            median_seconds=seconds,
            speedup=baseline / seconds,
            reduction_percent=reduction,
            peak_allocated_mib=allocated,
            peak_reserved_mib=reserved,
        )
        label = "1 (исходный)" if size == "0" else size
        lines.append(
            f"| {name} | {label} | {seconds:.3f} | {baseline / seconds:.2f} | "
            f"{reduction:.1f}% | {allocated:.1f} | {reserved:.1f} |"
        )
    summary[name] = dict(
        timing=rows,
        prediction_max_abs=max(row["prediction_max_abs"] for row in proof["groups"].values()),
        weighted_pearson_max_abs_delta=max(
            abs(row["weighted_pearson_delta"]) for row in proof["groups"].values()
        ),
    )
lines += ["", "## Корректность", ""]
for name, row in summary.items():
    lines.append(
        f"- {name}: max abs predictions delta {row['prediction_max_abs']:.9g}; "
        f"max abs WP delta {row['weighted_pearson_max_abs_delta']:.9g}."
    )
lines += [
    "- Прототип с группой 1 побитово совпал с исходным предсказанием.",
    (
        "- Для больших групп совпадение численное, не побитовое; допуски "
        "atol=rtol=2e-5, WP <=1e-6 пройдены с большим запасом."
    ),
    (
        "- Проверены каждый выход всех событий, порядок батчей, официальная маска и "
        "количество scored rows, независимость истории при перестановке потоков, "
        "неполная последняя группа и короткий последний чанк."
    ),
    (
        "- Веса, режим исходной сети и CPU/CUDA RNG не изменились. Хеши исходников "
        "hft и файлов артефактов до/после совпали."
    ),
    "",
    "## Вывод",
    "",
    (
        "Групповая валидация даёт существенное ускорение на этом оборудовании. Для "
        "внедрения стоит рассматривать группы 16 и 32 с отдельным параметром "
        "валидации: одинаковая группа для обучения и оценки не требуется. Формат "
        "checkpoint и submission менять не нужно. Прототип не встроен в hft."
    ),
    "",
    "Результат относится к локальной CUDA-валидации на RTX 3050 Laptop, PyTorch "
    + status["torch"]
    + (
        ". Размеры выборки и нагрузки, холодный диск и другое оборудование могут изменить "
        "эффект. Полный validation из 1873 батчей этим экспериментом не прогонялся; "
        "скорость submission не измерялась."
    ),
    "",
    (
        "Воспроизведение: README.md и config.yaml. Сырые результаты: results.json, "
        "*-correctness.json, sample.json, source-manifest.json, run.log. "
        "GPU-процесс, работавший перед экспериментом, завершился сам; конкурентные "
        "замеры не проводились."
    ),
]
(RUN / "REPORT.md").write_text("\n".join(lines) + "\n")
(RUN / "verification.json").write_text(
    json.dumps(
        dict(
            passed=True,
            sample=sample,
            status=status,
            models=summary,
            source_and_weights_hashes_verified=True,
            scope="standalone experiment; no production changes",
        ),
        indent=2,
    )
    + "\n"
)
print(json.dumps(summary, indent=2))
