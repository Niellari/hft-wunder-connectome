"""Canonical, compact participant run registry validation and report generation."""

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


def load_runs(path: Path) -> list[dict]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def validate_runs(runs: list[dict]) -> None:
    ids = [run.get("experiment_id") for run in runs]
    if not runs or len(ids) != len(set(ids)):
        raise ValueError("runs must be nonempty and use unique experiment_id values")
    for run in runs:
        missing = REQUIRED - set(run)
        if missing:
            raise ValueError(f"{run.get('experiment_id')}: missing {sorted(missing)}")
        scores = run["scores"]
        if not isinstance(scores, dict) or any(
            key not in scores for key in ("global_wp", "t0_wp", "t1_wp")
        ):
            raise ValueError(f"{run['experiment_id']}: incomplete WP metrics")
        if run["status"] not in FINISHED:
            raise ValueError(f"{run['experiment_id']}: unsupported finished status")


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
                "conclusion": meta.get("conclusion", "See report."),
                "limitations": meta.get("limitations", "Local protocol only."),
            }
        )
    return result


def render_results(series: list[dict]) -> str:
    lines = [
        "# Verified completed series\n",
        "Values are grouped by `protocol_id`. Do **not** compare Global WP across protocols. "
        "Rows are generated from `registry/runs.jsonl` plus `registry/series_metadata.json`.\n",
    ]
    for protocol in sorted({item["protocol_id"] for item in series}):
        lines += [
            f"## {protocol}\n",
            "| Experiment | Protocol | Baseline | Global WP | Delta | CI | Status | Report |\n",
            "|---|---|---|---:|---:|---|---|---|\n",
        ]
        for item in (row for row in series if row["protocol_id"] == protocol):
            score = "—" if item["best_global_wp"] is None else f"{item['best_global_wp']:.6f}"
            report = item["report"] or "—"
            cells = [
                item["title"],
                f"`{protocol}`",
                f"`{item['baseline_id'] or '—'}`",
                score,
                "see series",
                "see report",
                f"{item['completed_runs']} verified / {item['superseded_runs']} superseded",
                f"[{item['series_id']}]({report})",
            ]
            lines.append("| " + " | ".join(cells) + " |\n")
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
    write_if_changed(results_path, render_results(series))
    return series
