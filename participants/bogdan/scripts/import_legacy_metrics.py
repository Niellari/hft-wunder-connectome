"""Import compact, independently rescored legacy metrics into the participant registry."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

SERIES_BY_DIR = {
    "feature_matrix_v2": "feature-matrix-v2",
    "f2_decomposition_v1": "f2-decomposition-v1",
    "f2_scaling_v1": "f2-scaling-v1",
    "wave1_v1": "wave1-v1",
    "wave2_v1": "wave2-v1",
    "wave3_v1": "wave3-v1",
    "wave4_combined_v1": "wave4-v1",
}
REPORT_BY_SERIES = {
    "feature-matrix-v2": "experiments/01-feature-engineering/feature-matrix-v2/README.md",
    "f2-decomposition-v1": "experiments/01-feature-engineering/f2-decomposition-v1/README.md",
    "f2-scaling-v1": "experiments/01-feature-engineering/f2-scaling-v1/README.md",
    "wave1-v1": "experiments/01-feature-engineering/wave1-v1/README.md",
    "wave2-v1": "experiments/01-feature-engineering/wave2-v1/README.md",
    "wave3-v1": "experiments/02-temporal-representations/wave3-v1/README.md",
    "wave4-v1": "experiments/02-temporal-representations/wave4-v1/README.md",
}


def record(metric_path: Path) -> dict:
    raw = json.loads(metric_path.read_text(encoding="utf-8"))
    parent = metric_path.parents[2].name
    series_id = SERIES_BY_DIR[parent]
    source_id = raw["experiment_id"]
    suffix = metric_path.parent.name.removeprefix(source_id)
    experiment_id = source_id + suffix.replace("_", "-")
    metrics = raw.get("independent_rescore") or raw["metrics"]
    bootstrap = raw.get("cluster_bootstrap_vs_f2_b", {})
    ci = bootstrap.get("ci95") or bootstrap.get("interval_95")
    return {
        "experiment_id": experiment_id,
        "series_id": series_id,
        "hypothesis_id": source_id.split("-")[-1].upper(),
        "variant": source_id,
        "protocol_id": "f2-b-512x1024-dev32-seed42"
        if series_id.startswith("wave")
        else "feature-matrix-dev32-seed42",
        "split_id": "train-v1/dev32",
        "status": "superseded"
        if "provisional" in metric_path.parent.name
        else "completed_verified",
        "baseline_id": "hft-micro-f2-scaling-v1-b" if series_id.startswith("wave") else None,
        "scores": {
            "global_wp": metrics["weighted_pearson"],
            "t0_wp": metrics["t0"],
            "t1_wp": metrics["t1"],
        },
        "delta_global_wp": bootstrap.get("mean_delta") or bootstrap.get("delta"),
        "uncertainty": {"ci95": ci} if ci else None,
        "source": {
            "commit": "eedec421a82521de50853ac9dc0ecdab41edbb75",
            "code": "participants/bogdan/research/hft_micro",
            "report": REPORT_BY_SERIES[series_id],
            "legacy_metrics": (
                f"outputs/hft_micro/{parent}/runs/{metric_path.parent.name}/metrics.json"
            ),
        },
        "artifacts": {
            "metrics": "verified compact local metrics at legacy_metrics",
            "predictions": "local ignored NPZ; independently rescored before registry import",
            "weights": "local ignored CatBoost/MLP artifacts",
        },
        "limitations": "Local dev protocol only; no official validation or protected holdout.",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--legacy-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = [
        record(path)
        for path in sorted(args.legacy_root.glob("*/runs/*/metrics.json"))
        if path.parents[2].name in SERIES_BY_DIR
    ]
    ids = [row["experiment_id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("legacy output paths do not yield unique identifiers")
    args.output.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )
    print(f"imported {len(rows)} individual completed run records")


if __name__ == "__main__":
    main()
