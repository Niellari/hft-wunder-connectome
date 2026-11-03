"""Build the final Feature A/B 36 registry package from immutable run artifacts."""
from __future__ import annotations

import csv
import json
import math
import statistics
import zipfile
from collections import defaultdict
from pathlib import Path


ROOT_FAMILIES = (
    "CROSS STACK BAND RESID WAVE EVAGE EVFLOW LEAD RECUR ACF SURPR SHIFT "
    "HAWKS ORDENT SPREAD DEPLET DETREND R01 R02 R03 E04_CONTROL R04 R05 "
    "R06 R07 R08 R09 R10 R11 R12"
).split()
CANONICAL_FAMILIES = "PIVOT LEVEL LINES BREAK SHAPE BOCPD MSENT".split()
ALGORITHMS = ("catboost", "xgboost")
REPLICAS = (1, 2, 3)


def load(path: Path):
    with path.open(encoding="utf-8") as fh:
        return json.load(fh)


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def metric_row(data: dict, family: str, source: str, metrics_path: Path, baseline: dict) -> dict:
    metric = data["metrics"]
    cpu = data.get("cpu_inference", {})
    key = (data["algorithm"], int(data["train_replica"]))
    baseline_wp = baseline[key]
    pred = metrics_path.parent / "validation_predictions.npz"
    return {
        "family": family,
        "source": source,
        "status": data["status"],
        "algorithm": data["algorithm"],
        "train_replica": data["train_replica"],
        "architecture": data.get("architecture", ""),
        "feature_count": data.get("feature_count", ""),
        "weighted_pearson": metric["weighted_pearson"],
        "t0": metric["t0"],
        "t1": metric["t1"],
        "baseline_weighted_pearson": baseline_wp,
        "paired_delta_to_A_192": metric["weighted_pearson"] - baseline_wp,
        "training_seconds": data.get("seconds", ""),
        "model_bytes": data.get("model_bytes", ""),
        "cpu_rows_per_second": cpu.get("rows_per_second", ""),
        "cpu_p50_seconds": cpu.get("p50_seconds", ""),
        "cpu_p95_seconds": cpu.get("p95_seconds", ""),
        "cpu_max_seconds": cpu.get("max_seconds", ""),
        "metrics_path": str(metrics_path),
        "predictions_path": str(pred) if pred.exists() else "",
        "parameters_sha256": data.get("parameters_sha256", ""),
    }


def main() -> None:
    here = Path(__file__).resolve().parents[2]
    out = here / "outputs" / "feature_ab_36"
    a_manifest_path = out / "a_manifest.json"
    a = load(a_manifest_path)
    base_features = a["candidate"]["ordered_columns"]
    base_set = set(base_features)
    baseline = {(m["algorithm"], int(m["train_replica"])): m["metrics"]["weighted_pearson"] for m in a["models"]}
    if len(baseline) != 6:
        raise RuntimeError("A-192 manifest must contain exactly six model records")

    rows: list[dict] = []
    baseline_rows: list[dict] = []
    for model in a["models"]:
        metric = model["metrics"]
        key = (model["algorithm"], int(model["train_replica"]))
        record = {
            "family": "A_192",
            "source": "frozen_A_192",
            "status": a["status"],
            "algorithm": key[0], "train_replica": key[1],
            "architecture": a["architecture"][key[0]], "feature_count": len(base_features),
            "weighted_pearson": metric["weighted_pearson"], "t0": metric["t0"], "t1": metric["t1"],
            "baseline_weighted_pearson": metric["weighted_pearson"], "paired_delta_to_A_192": 0.0,
            "training_seconds": "", "model_bytes": model["model"]["bytes"],
            "cpu_rows_per_second": "", "cpu_p50_seconds": "", "cpu_p95_seconds": "", "cpu_max_seconds": "",
            "metrics_path": str(a_manifest_path), "predictions_path": model["predictions"]["path"],
            "parameters_sha256": model["model"]["sha256"],
        }
        baseline_rows.append(record)

    for family in ROOT_FAMILIES:
        for algorithm in ALGORITHMS:
            for replica in REPLICAS:
                path = out / family / f"{algorithm}_train_{replica}" / "metrics.json"
                if not path.exists():
                    raise RuntimeError(f"missing original record: {path}")
                data = load(path)
                if data.get("status") != "completed_verified":
                    raise RuntimeError(f"nonterminal original record: {path}")
                rows.append(metric_row(data, family, "registry_original", path, baseline))
    canonical_root = out / "canonical_v1"
    resolution = load(canonical_root / "resolution_manifest.json")
    for family in CANONICAL_FAMILIES:
        for algorithm in ALGORITHMS:
            for replica in REPLICAS:
                path = canonical_root / family / f"{algorithm}_train_{replica}" / "metrics.json"
                if not path.exists():
                    raise RuntimeError(f"missing canonical record: {path}")
                data = load(path)
                if data.get("status") != "completed_verified":
                    raise RuntimeError(f"nonterminal canonical record: {path}")
                rows.append(metric_row(data, family, "canonical-v1", path, baseline))
    if len(rows) != 37 * 6:
        raise RuntimeError(f"expected 222 A/B records, got {len(rows)}")

    # all model rows first carry the individual six metrics for every experiment.
    all_rows = baseline_rows + rows
    numeric = ("weighted_pearson", "t0", "t1", "baseline_weighted_pearson", "paired_delta_to_A_192")
    groups = defaultdict(list)
    for row in all_rows:
        groups[row["family"]].append(row)
    summaries = []
    for family, members in sorted(groups.items()):
        values = [float(x["weighted_pearson"]) for x in members]
        deltas = [float(x["paired_delta_to_A_192"]) for x in members]
        summaries.append({
            "family": family, "source": members[0]["source"], "status": "frozen_verified" if family == "A_192" else "completed_verified",
            "models": len(members), "mean_weighted_pearson": statistics.mean(values),
            "std_weighted_pearson": statistics.pstdev(values), "min_weighted_pearson": min(values),
            "max_weighted_pearson": max(values), "mean_paired_delta_to_A_192": statistics.mean(deltas),
            "feature_count": members[0]["feature_count"],
        })
    means = {row["family"]: row["mean_weighted_pearson"] for row in summaries}
    for row in all_rows:
        row["family_mean_weighted_pearson"] = means[row["family"]]

    model_fields = list(all_rows[0].keys())
    summary_fields = list(summaries[0].keys())
    write_csv(out / "all_model_metrics.csv", all_rows, model_fields)
    write_csv(out / "family_summary.csv", summaries, summary_fields)
    write_csv(out / "summary.csv", summaries, summary_fields)

    # Importance: retain every available persisted importance and transparently mark gaps.
    imp_rows, coverage = [], []
    native_path = out / "feature_importance_native.csv"
    native = list(csv.DictReader(native_path.open(encoding="utf-8"))) if native_path.exists() else []
    native_by = defaultdict(list)
    for item in native:
        native_by[(item["family"], item["algorithm"], int(item["train_replica"]))].append(item)
    for row in all_rows:
        key = (row["family"], row["algorithm"], int(row["train_replica"]))
        if row["family"] == "A_192":
            items = native_by.get(key, [])
        else:
            mp = Path(row["metrics_path"]).parent / "feature_importance.json"
            if mp.exists():
                content = load(mp)
                values = content.get("importance", content) if isinstance(content, dict) else {}
                items = [{"feature": k, "importance": v, "method": content.get("method", "persisted") if isinstance(content, dict) else "persisted"} for k, v in values.items() if isinstance(v, (int, float))]
            else:
                items = native_by.get(key, [])
        if not items:
            coverage.append({"family": key[0], "algorithm": key[1], "train_replica": key[2], "status": "not_saved", "detail": "No persisted native importance artifact"})
            continue
        usable = []
        for item in items:
            try:
                value = float(item["importance"])
            except (KeyError, TypeError, ValueError):
                continue
            if math.isfinite(value):
                usable.append((item, value))
        if not usable:
            coverage[-1]["status"] = "not_saved"
            coverage[-1]["detail"] = "Persisted importance artifact contains no numeric values"
            continue
        total = sum(max(0.0, value) for _, value in usable)
        coverage.append({"family": key[0], "algorithm": key[1], "train_replica": key[2], "status": "available", "detail": items[0].get("method", "native")})
        for item, value in usable:
            scope = "A_192" if item["feature"] in base_set else f"B_{key[0]}"
            imp_rows.append({"family": key[0], "algorithm": key[1], "train_replica": key[2], "method": item.get("method", "native"), "scope": scope, "feature": item["feature"], "importance": value, "normalized_share": max(0.0, value) / total if total else 0.0})
    write_csv(out / "importance_distribution.csv", imp_rows, ["family", "algorithm", "train_replica", "method", "scope", "feature", "importance", "normalized_share"])
    write_csv(out / "importance_coverage.csv", coverage, ["family", "algorithm", "train_replica", "status", "detail"])

    # Preserve prior CPU bench rows and add the canonical metrics where timing was persisted.
    cpu_rows = list(csv.DictReader((out / "cpu_model_benchmark.csv").open(encoding="utf-8")))
    existing_cpu = {(x["family"], x["algorithm"], int(x["train_replica"])) for x in cpu_rows}
    for row in rows:
        key = (row["family"], row["algorithm"], int(row["train_replica"]))
        if key not in existing_cpu and row["cpu_rows_per_second"] != "":
            cpu_rows.append({"family": key[0], "algorithm": key[1], "train_replica": key[2], "scope": "full_validation_chunks", "rows_per_repeat": 20000, "repeats": 32, "seconds": row["cpu_p50_seconds"], "rows_per_second": row["cpu_rows_per_second"], "feature_count": row["feature_count"], "thread_count": ""})
    cpu_fields = list(cpu_rows[0].keys())
    write_csv(out / "cpu_inference.csv", cpu_rows, cpu_fields)

    status = {
        "status": "all_families_completed_aggregated",
        "frozen_baseline": "A_192_tie_aware",
        "baseline_models": 6, "completed_families": 37, "blocked_families": 0,
        "completed_ab_models": 222, "total_model_metric_rows": len(all_rows),
        "canonical_v1_specification_commit": resolution["specification_commit"],
        "canonical_v1_families": CANONICAL_FAMILIES,
    }
    (out / "registry_status.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    (out / "metrics.json").write_text(json.dumps({**status, "family_summaries": summaries}, indent=2) + "\n", encoding="utf-8")
    ranked = sorted((s for s in summaries if s["family"] != "A_192"), key=lambda x: x["mean_weighted_pearson"], reverse=True)
    report = [
        "# Feature A/B Registry 36 — final aggregate",
        "",
        "## Terminal status",
        "",
        f"- Frozen reference A: tie-aware F2-192, mean WP **{a['approved_mean_global_wp']:.12f}** (6 models).",
        "- A/B registry: **37/37** terminal completed families, **222/222** completed A/B model records; no blocked families.",
        f"- Canonical-v1 provenance for PIVOT, LEVEL, LINES, BREAK, SHAPE, BOCPD and MSENT: specification commit `{resolution['specification_commit']}`.",
        "- No frozen-A model was retrained; this aggregate only reads persisted metrics and artifacts.",
        "",
        "## Complete data",
        "",
        "`all_model_metrics.csv` contains one row for each of the six frozen-A models and each of the 222 A/B models: target-wise metrics, weighted Pearson, family mean, and aligned paired delta to the corresponding A-192 algorithm/replica.",
        "`family_summary.csv` contains all 38 rows (A-192 plus 37 families). `importance_distribution.csv`, `importance_coverage.csv`, and `cpu_inference.csv` retain the available native artifacts and explicitly mark missing persisted coverage rather than inferring it.",
        "",
        "## Highest mean weighted Pearson among A/B families",
        "",
        "| Family | Mean WP | Mean paired delta to A-192 |",
        "|---|---:|---:|",
    ]
    for item in ranked[:10]:
        report.append(f"| {item['family']} | {item['mean_weighted_pearson']:.12f} | {item['mean_paired_delta_to_A_192']:+.12f} |")
    report.append("")
    (out / "FINAL_REPORT.md").write_text("\n".join(report) + "\n", encoding="utf-8")

    package = out / "feature_ab_36_results.zip"
    members = ["FINAL_REPORT.md", "all_model_metrics.csv", "family_summary.csv", "summary.csv", "importance_distribution.csv", "importance_coverage.csv", "cpu_inference.csv", "metrics.json", "registry_status.json", "a_manifest.json", "canonical_v1/resolution_manifest.json"]
    with zipfile.ZipFile(package, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for name in members:
            archive.write(out / name, name)
    with zipfile.ZipFile(package) as archive:
        if set(archive.namelist()) != set(members):
            raise RuntimeError("archive content validation failed")
        if any("model" in p.lower() and not p.endswith("all_model_metrics.csv") for p in archive.namelist()):
            raise RuntimeError("archive must not include model weights")
    print(json.dumps({"archive": str(package), "model_rows": len(all_rows), "families": len(summaries), "members": members}, indent=2))


if __name__ == "__main__":
    main()
