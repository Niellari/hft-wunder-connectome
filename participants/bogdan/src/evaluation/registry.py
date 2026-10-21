"""Проверяет канонический реестр запусков и строит историю исследований."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

REQUIRED = {
    "experiment_id",
    "series_id",
    "variant",
    "protocol_id",
    "split_id",
    "status",
    "baseline_id",
    "scores",
    "source",
    "artifacts",
    "limitations",
}
FINISHED = {"completed_verified", "superseded"}
ORIGINAL_29 = (
    "S01",
    "S02",
    "S03",
    "S04",
    "S05",
    "S06",
    "S07",
    "E01",
    "E02",
    "E03",
    "E04",
    "E05",
    "E06",
    "T01",
    "T02",
    "T03",
    "T04",
    "T05",
    "T06",
    "T07",
    "T08",
    "T09",
    "X01",
    "X02",
    "X03",
    "X04",
    "L01",
    "L02",
    "L03",
)

# Это только подписи представления: метрики и provenance хранятся в runs.jsonl.
DESCRIPTIONS = {
    "F0": "Базовый набор документированных каналов",
    "F1": "Первая семья причинных признаков",
    "F2": "Выбранная семья причинных признаков F2",
    "F3": "Альтернативная семья причинных признаков",
    "F4": "Альтернативная семья причинных признаков",
    "P": "Декомпозиция F2: компонент P",
    "PD": "Декомпозиция F2: компонент P+PD",
    "VT": "Декомпозиция F2: компонент VT",
    "B": "Масштабирование F2: 512 последовательностей × 1 024 строки",
    "C": "Масштабирование F2: 2 048 × 256",
    "D": "Масштабирование F2: 512 × 4 096",
    "E": "Масштабирование F2: 2 048 × 1 024",
    "S01": "Профили порядковых статистик по документированным группам",
    "S02": "Концентрация, доля top-k и ранговые разрывы",
    "S04": "Латентные факторы, обученные только на train, и ошибки реконструкции",
    "S07": "Квантильные и хвостовые асимметрии сторон",
    "E01": "Причинные агрегаты положительного и отрицательного change-flow",
    "E02": "Возраст изменений, длина серий и burstiness обновлений",
    "E05": "Шок относительно train-масштаба и совпадающие экстремумы",
    "S03": "Устойчивое сопоставление совместно изменяющихся каналов, обученное на train",
    "S03_CONTROL": "Контроль со случайным сопоставлением",
    "S05": "Признаки графа частичных корреляций",
    "S05_CONTROL": "Контроль с перемешанным графом",
    "E03": "Причинный proxy истощения и восстановления после шока",
    "E04": "Proxy расхождения активности и формы состояния",
    "E04_CONTROL": "Контроль только с активностью",
    "E06": "Состояния затухающего возбуждения наблюдаемых обновлений",
    "T01_128": "Причинные сводки истории длиной 128 строк",
    "T01_512": "Причинные сводки истории длиной 512 строк",
    "T01_2048": "Причинные сводки истории длиной 2 048 строк",
    "T01_NEAR": "Контроль ближней истории",
    "T02_EVENT": "История, индексированная событиями",
    "T02_ROW": "Контроль с обычной построчной историей",
    "T03_CUSUM": "Состояние смены режима CUSUM",
    "T03_LOCAL": "Контроль локальной инновации",
    "T05_HAAR": "Причинные контрасты и энергии Haar",
    "T05_STATS": "Контроль с rolling-статистиками",
    "T09_RECURRENCE": "Ординальное/recurrence-представление",
    "T09_SHUFFLED_STATE": "Контроль с перемешанным состоянием",
    "T06": "Ограниченная библиотека нелинейных причинных оконных статистик",
    "T04_SIGNATURE": "Упорядоченные подписи второго порядка",
    "T04_LEADLAG": "Упорядоченные cross-term lead-lag",
    "T04_CONTROL": "Контроль первого порядка",
    "T07_KERNELS": "Фиксированный причинный dilated kernel pooling",
    "T07_CONTROL": "Проекционный контроль",
    "T08_MOTIFS": "Временные мотивы, извлечённые из train",
    "T08_SHUFFLED": "Контроль с перемешанными мотивами",
}
CONTROL_IDS = {
    "S03": "S03_CONTROL",
    "S05": "S05_CONTROL",
    "E04": "E04_CONTROL",
    "T02_EVENT": "T02_ROW",
    "T03_CUSUM": "T03_LOCAL",
    "T05_HAAR": "T05_STATS",
    "T09_RECURRENCE": "T09_SHUFFLED_STATE",
    "T04_SIGNATURE": "T04_CONTROL",
    "T07_KERNELS": "T07_CONTROL",
    "T08_MOTIFS": "T08_SHUFFLED",
}


def load_runs(path: Path) -> list[dict]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def validate_runs(runs: list[dict]) -> None:
    ids = [run.get("experiment_id") for run in runs]
    if not runs or len(ids) != len(set(ids)):
        raise ValueError("реестр не должен быть пустым, а experiment_id должны быть уникальны")
    for run in runs:
        missing = REQUIRED - set(run)
        if missing:
            raise ValueError(f"{run.get('experiment_id')}: missing {sorted(missing)}")
        scores = run["scores"]
        if not isinstance(scores, dict) or not isinstance(scores.get("global_wp"), (int, float)):
            raise ValueError(f"{run['experiment_id']}: отсутствует Global WP")
        for target in ("t0_wp", "t1_wp"):
            if (
                target in scores
                and scores[target] is not None
                and not isinstance(scores[target], (int, float))
            ):
                raise ValueError(f"{run['experiment_id']}: некорректный {target}")
        if run["status"] not in FINISHED:
            raise ValueError(f"{run['experiment_id']}: неподдерживаемый конечный status")


def build_series(runs: list[dict], metadata: dict[str, dict]) -> list[dict]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for run in runs:
        grouped[run["series_id"]].append(run)
    result = []
    for series_id, series_runs in sorted(grouped.items()):
        meta = metadata.get(series_id, {})
        verified = [run for run in series_runs if run["status"] == "completed_verified"]
        best = max(verified, key=lambda run: run["scores"]["global_wp"], default=None)
        result.append(
            {
                "series_id": series_id,
                "protocol_id": meta.get("protocol_id", best["protocol_id"] if best else None),
                "title": meta.get("title", series_id),
                "direction": meta.get("direction", "unclassified"),
                "report": meta.get("report"),
                "baseline_id": meta.get("baseline_id"),
                "completed_runs": len(verified),
                "superseded_runs": len(series_runs) - len(verified),
                "best_run": best["experiment_id"] if best else None,
                "best_global_wp": best["scores"]["global_wp"] if best else None,
                "conclusion": meta.get("conclusion", "См. отчёт."),
                "limitations": meta.get("limitations", "Только локальный протокол."),
            }
        )
    return result


def _description(run: dict) -> str:
    return run.get("what_tested") or DESCRIPTIONS.get(run.get("hypothesis_id"), run["variant"])


def _source(run: dict) -> str:
    report = run["source"].get("report")
    return f"[{run['series_id']}]({report})" if report else "—"


def _delta(run: dict, by_id: dict[str, dict]) -> str:
    value = run.get("delta_global_wp")
    if value is None and run.get("baseline_id") in by_id:
        value = run["scores"]["global_wp"] - by_id[run["baseline_id"]]["scores"]["global_wp"]
    return "—" if value is None else f"{value:+.6f}"


def _control(run: dict, by_hypothesis: dict[str, dict]) -> str:
    value = run.get("control")
    if value is None:
        control_id = CONTROL_IDS.get(run.get("hypothesis_id"))
        control = by_hypothesis.get(control_id)
        if control:
            value = {
                "id": control_id,
                "delta_global_wp": run["scores"]["global_wp"] - control["scores"]["global_wp"],
            }
    if not value:
        return "—"
    if isinstance(value, dict):
        suffix = (
            "" if value.get("delta_global_wp") is None else f" ({value['delta_global_wp']:+.6f})"
        )
        return f"`{value.get('id', 'control')}`{suffix}"
    return f"`{value}`"


def _row(run: dict, by_id: dict[str, dict], by_hypothesis: dict[str, dict]) -> str:
    status = (
        "исторический; исключён"
        if run["status"] == "superseded"
        else run.get("result_status", "проверен")
    )
    uncertainty = run.get("uncertainty") or {}
    ci = uncertainty.get("ci95")
    if ci and ci[0] > 0:
        default = (
            "Локальный CI положителен; без учёта множественных проверок и holdout "
            "это лишь exploratory-результат."
        )
    elif ci and ci[1] < 0:
        default = "Локальный CI отрицателен относительно baseline; вариант не следует продвигать."
    elif ci:
        default = "Точечное сравнение неубедительно: локальный CI пересекает ноль."
    else:
        default = (
            "Парный CI не восстановлен; это только описательное сравнение на фиксированном dev."
        )
    conclusion = run.get("conclusion", default)
    return (
        "| "
        + " | ".join(
            (
                f"`{run.get('hypothesis_id', run['experiment_id'])}`",
                _description(run),
                f"{run['scores']['global_wp']:.6f}",
                _delta(run, by_id),
                _control(run, by_hypothesis),
                conclusion,
                status,
                _source(run),
            )
        )
        + " |\n"
    )


def _matches_original(run: dict, hypothesis_id: str) -> bool:
    value = run.get("hypothesis_id", "")
    return value == hypothesis_id or value.startswith(f"{hypothesis_id}_")


def render_results(runs: list[dict], series: list[dict]) -> str:
    f2b = next(run for run in runs if run["experiment_id"] == "hft-micro-f2-scaling-v1-b")
    baseline_wp = f2b["scores"]["global_wp"]
    lines = [
        "# Alfa Connectome — история исследований HFT MICRO\n",
        "## Краткое резюме\n",
        (
            "Задача — причинный прогноз двух таргетов, оцениваемый Global Weighted Pearson. "
            "Главный сопоставимый локальный протокол `f2-b-512x1024-dev32-seed42`: "
            "seed 42, 512 train-role последовательностей × 1 024 post-warm-up строк, "
            "неизменяемый dev из 32 последовательностей, preprocessing только на train "
            "и sequence-local причинные преобразования. Его reference F2-B равен "
            f"{baseline_wp:.6f}. "
            "Официальная валидация и protected holdout здесь не публикуются.\n\n"
        ),
        (
            "Лучшая наблюдаемая точка в общем протоколе F2-B — зафиксированный Stage C "
            "`S02+E04+P1` (0.371388), далее E04 только с activity (0.370756) и S02 (0.370373). "
            "Его парный интервал относительно S02+E04 пересекает ноль, поэтому модель не "
            "продвигается. Все приведённые оценки — сохранённые dev predictions, независимо "
            "пересчитанные там, где это указано в closure. Это exploratory-измерения на одном "
            "фиксированном dev, не рейтинг между protocol_id и не доказательство обобщения.\n\n"
        ),
        (
            "## Протоколы и сила свидетельств\n\n"
            "| Protocol | Назначение / reference | Область сравнения и ограничение |\n"
            "|---|---|---|\n"
            "| `feature-matrix-dev32-seed42` | Feature Matrix, декомпозиция и scaling данных "
            "| Ранний dev32; сравнение допустимо только внутри этого блока. |\n"
            "| `f2-b-512x1024-dev32-seed42` | Reference F2-B и Waves 1–6 "
            "| Один повторно использованный dev из 32 последовательностей; "
            "нет official/holdout-подтверждения. |\n\n"
        ),
        (
            "В таблицах **Δ baseline** — сохранённая разность с baseline строки. "
            "**Контроль / Δ к нему** — только matched-сравнение дизайна, а не новый baseline.\n\n"
        ),
        "## Покрытие исходных 29 гипотез\n\n",
        (
            "Этот индекс строится из того же реестра, что и подробные таблицы ниже. У одной "
            "гипотезы может быть несколько реализаций и matched-контроль; отрицательные "
            "результаты не исключаются.\n\n"
        ),
        "| Исходная гипотеза | Завершённые сохранённые варианты | Где оценивалась |\n"
        "|---|---|---|\n",
    ]
    for hypothesis_id in ORIGINAL_29:
        matches = [run for run in runs if _matches_original(run, hypothesis_id)]
        variants = ", ".join(f"`{run['hypothesis_id']}`" for run in matches) or "не восстановлено"
        reports = sorted(
            {run["source"].get("report") for run in matches if run["source"].get("report")}
        )
        source = (
            f"[подробные строки]({reports[0]})"
            if reports
            else "[Stage 0](../../research/hft_micro/PREPROCESSING_STAGE0_REPORT.md)"
        )
        lines.append(f"| `{hypothesis_id}` | {variants} | {source} |\n")
    lines.append("\n")
    by_series: dict[str, list[dict]] = defaultdict(list)
    by_id = {run["experiment_id"]: run for run in runs}
    by_hypothesis = {
        run["hypothesis_id"]: run for run in runs if run["status"] == "completed_verified"
    }
    for run in runs:
        by_series[run["series_id"]].append(run)
    order = {"wave6-v1": 1, "wave6-stagec-v1": 2}
    for item in sorted(
        series, key=lambda item: (order.get(item["series_id"], 0), item["series_id"])
    ):
        rows = by_series[item["series_id"]]
        verified = [run for run in rows if run["status"] == "completed_verified"]
        historical = [run for run in rows if run["status"] == "superseded"]
        lines += [
            f"## {item['title']}\n\n",
            (
                f"{item['conclusion']} **Scope:** {item['limitations']} "
                f"[Подробный отчёт]({item['report']}).\n\n"
            ),
            (
                "| ID | Что проверялось | Global WP | Δ baseline | Контроль / Δ к нему "
                "| Вывод | Статус свидетельств "
                "| Источник |\n"
            ),
            "|---|---|---:|---:|---|---|---|---|\n",
        ]
        lines.extend(_row(run, by_id, by_hypothesis) for run in verified)
        if historical:
            lines += [
                (
                    "\nИсторические invalid/superseded попытки сохранены для provenance, "
                    "но исключены из канонических сравнений.\n\n"
                ),
                (
                    "| ID | Что проверялось | Global WP | Δ baseline | Контроль / Δ к нему "
                    "| Вывод | Статус свидетельств "
                    "| Источник |\n"
                ),
                "|---|---|---:|---:|---|---|---|---|\n",
            ]
            lines.extend(_row(run, by_id, by_hypothesis) for run in historical)
        lines.append("\n")
    return "".join(lines).rstrip() + "\n"


def write_if_changed(path: Path, content: str) -> None:
    if not path.exists() or path.read_text(encoding="utf-8") != content:
        path.write_text(content, encoding="utf-8")


def generate_outputs(registry_dir: Path, results_path: Path) -> list[dict]:
    runs = load_runs(registry_dir / "runs.jsonl")
    validate_runs(runs)
    metadata = json.loads((registry_dir / "series_metadata.json").read_text(encoding="utf-8"))
    series = build_series(runs, metadata)
    write_if_changed(
        registry_dir / "series.json", json.dumps(series, ensure_ascii=False, indent=2) + "\n"
    )
    write_if_changed(results_path, render_results(runs, series))
    return series


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[4]
    generate_outputs(root / "participants/bogdan/registry", root / "participants/bogdan/RESULTS.md")
