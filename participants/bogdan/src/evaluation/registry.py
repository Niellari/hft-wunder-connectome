"""Validate the canonical run registry and render the research history."""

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

# Presentation labels only: scores and provenance remain exclusively in runs.jsonl.
DESCRIPTIONS = {
    "F0": "Raw documented channels baseline",
    "F1": "First causal feature family",
    "F2": "Selected causal F2 feature family",
    "F3": "Alternative causal feature family",
    "F4": "Alternative causal feature family",
    "P": "F2 decomposition: P component",
    "PD": "F2 decomposition: P+PD component",
    "VT": "F2 decomposition: VT component",
    "B": "F2 scaling: 512 sequences × 1,024 rows",
    "C": "F2 scaling: 2,048 × 256",
    "D": "F2 scaling: 512 × 4,096",
    "E": "F2 scaling: 2,048 × 1,024",
    "S01": "Order-statistic distribution profiles across documented groups",
    "S02": "Concentration, top-k share and rank-gap features",
    "S04": "Train-only latent factor projections and residuals",
    "S07": "Side-specific quantile/tail asymmetry profiles",
    "E01": "Causal positive/negative change-flow aggregates",
    "E02": "Age, run-length and update-burstiness statistics",
    "E05": "Train-scaled surprise and coincident extremes",
    "S03": "Train-only stable co-update matching",
    "S03_CONTROL": "Random-matching control",
    "S05": "Partial-correlation graph features",
    "S05_CONTROL": "Shuffled-graph control",
    "E03": "Causal shock depletion/recovery proxy",
    "E04": "Activity/shape disagreement proxy",
    "E04_CONTROL": "Activity-only control",
    "E06": "Observed-update excitation states",
    "T01_128": "128-row causal history summaries",
    "T01_512": "512-row causal history summaries",
    "T01_2048": "2,048-row causal history summaries",
    "T01_NEAR": "Near-history control",
    "T02_EVENT": "Event-indexed causal history",
    "T02_ROW": "Row-history control",
    "T03_CUSUM": "CUSUM change-point state",
    "T03_LOCAL": "Local-innovation control",
    "T05_HAAR": "Causal Haar contrasts and energies",
    "T05_STATS": "Rolling-statistics control",
    "T09_RECURRENCE": "Ordinal/recurrence representation",
    "T09_SHUFFLED_STATE": "Shuffled-state control",
    "T06": "Bounded nonlinear causal window statistics",
    "T04_SIGNATURE": "Depth-2 ordered signatures",
    "T04_LEADLAG": "Lead-lag ordered cross terms",
    "T04_CONTROL": "First-order control",
    "T07_KERNELS": "Fixed causal dilated kernel pooling",
    "T07_CONTROL": "Projection control",
    "T08_MOTIFS": "Train-derived temporal motifs",
    "T08_SHUFFLED": "Shuffled-motif control",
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
        raise ValueError("runs must be nonempty and use unique experiment_id values")
    for run in runs:
        missing = REQUIRED - set(run)
        if missing:
            raise ValueError(f"{run.get('experiment_id')}: missing {sorted(missing)}")
        scores = run["scores"]
        if not isinstance(scores, dict) or not isinstance(scores.get("global_wp"), (int, float)):
            raise ValueError(f"{run['experiment_id']}: missing Global WP")
        for target in ("t0_wp", "t1_wp"):
            if (
                target in scores
                and scores[target] is not None
                and not isinstance(scores[target], (int, float))
            ):
                raise ValueError(f"{run['experiment_id']}: invalid {target}")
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
        "historical; excluded"
        if run["status"] == "superseded"
        else run.get("result_status", "verified")
    )
    uncertainty = run.get("uncertainty") or {}
    ci = uncertainty.get("ci95")
    if ci and ci[0] > 0:
        default = "Positive local CI; still exploratory without multiplicity/holdout confirmation."
    elif ci and ci[1] < 0:
        default = "Negative local CI versus baseline; do not promote."
    elif ci:
        default = "Point comparison is inconclusive: local CI crosses zero."
    else:
        default = "No paired CI was restored; descriptive fixed-dev comparison only."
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
        "# Alfa Connectome — HFT MICRO research history\n",
        "## Executive summary\n",
        (
            "The task is two-target causal forecasting scored by Global Weighted Pearson. "
            "The main comparable local protocol is `f2-b-512x1024-dev32-seed42`: "
            "seed 42, 512 train-role sequences × 1,024 post-warm-up rows, "
            "immutable 32-sequence dev, train-only preprocessing, and sequence-local "
            f"causal transforms. Its operational reference is F2-B ({baseline_wp:.6f}). "
            "No official validation or protected holdout result is published here.\n\n"
        ),
        (
            "The highest observed point in the common F2-B protocol is locked Stage C "
            "`S02+E04+P1` (0.371388), followed by E04 activity-only (0.370756) and "
            "S02 (0.370373). Its paired interval versus S02+E04 crosses zero, so it is "
            "not a promoted model. All scores below are independently rescored saved dev "
            "predictions when the source closure says so. They are exploratory fixed-dev "
            "measurements, not rankable claims across protocol IDs or a generalization result.\n\n"
        ),
        (
            "## Protocol map and evidence\n\n"
            "| Protocol | Purpose / reference | Scope and limitation |\n"
            "|---|---|---|\n"
            "| `feature-matrix-dev32-seed42` | Feature Matrix, decomposition and data scaling "
            "| Earlier dev32 protocol; compare only inside this block. |\n"
            "| `f2-b-512x1024-dev32-seed42` | F2-B reference and Waves 1–6 "
            "| One reused immutable 32-sequence dev set; no official/holdout confirmation. |\n\n"
        ),
        (
            "Table columns: **Δ baseline** is the recorded delta to that row's declared "
            "baseline. **Control / Δ to it** is only a matched design comparison; it must "
            "not be confused with a new baseline.\n\n"
        ),
        "## Coverage of the original 29 hypotheses\n\n",
        (
            "This index is generated from the same run registry as the detailed tables below. "
            "A hypothesis may have several implemented variants and a matched control; none "
            "is omitted merely because its result was negative.\n\n"
        ),
        "| Original hypothesis | Completed recorded variants | Where evaluated |\n|---|---|---|\n",
    ]
    for hypothesis_id in ORIGINAL_29:
        matches = [run for run in runs if _matches_original(run, hypothesis_id)]
        variants = ", ".join(f"`{run['hypothesis_id']}`" for run in matches) or "not restored"
        reports = sorted(
            {run["source"].get("report") for run in matches if run["source"].get("report")}
        )
        source = (
            f"[detailed rows]({reports[0]})"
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
                f"[Detailed report]({item['report']}).\n\n"
            ),
            (
                "| ID | What was tested | Global WP | Δ baseline | Control / Δ to it "
                "| Conclusion | Evidence status | Source |\n"
            ),
            "|---|---|---:|---:|---|---|---|---|\n",
        ]
        lines.extend(_row(run, by_id, by_hypothesis) for run in verified)
        if historical:
            lines += [
                (
                    "\nHistorical invalid/superseded attempts are retained for provenance "
                    "and excluded from canonical comparisons.\n\n"
                ),
                (
                    "| ID | What was tested | Global WP | Δ baseline | Control / Δ to it "
                    "| Conclusion | Evidence status | Source |\n"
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
