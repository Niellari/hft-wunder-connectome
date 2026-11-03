"""Write auditable tables and a concise report for the completed B-252 run."""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


FAMILY_PREFIXES = {
    "A_192": (),
    "RESID": ("resid_",),
    "LEAD": ("lead_",),
    "DETREND": ("detrend_",),
    "BOCPD": ("bocpd_",),
    "R12_GROUP_PCA_VOLUME": ("group_pca_volume_",),
    "R06_GROUP_PCA_PRICE": ("group_pca_price_",),
}


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def family(name: str) -> str:
    for label, prefixes in FAMILY_PREFIXES.items():
        if prefixes and name.startswith(prefixes):
            return label
    return "A_192"


def write_csv(path: Path, rows: list[dict]) -> None:
    keys = list(rows[0]) if rows else []
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--a-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summary = load(args.output / "summary.json")
    a = load(args.a_manifest)
    if summary.get("status") != "completed_verified" or a.get("status") != "frozen_verified":
        raise RuntimeError("both A and B must be verified before reporting")
    baseline = {(r["algorithm"], r["train_replica"]): r["metrics"]["weighted_pearson"] for r in a["models"]}
    records = sorted(summary["records"], key=lambda r: (r["algorithm"], r["train_replica"]))
    if len(records) != 6 or any(r["status"] != "completed_verified" for r in records):
        raise RuntimeError("six completed B records are required")
    rows, cpu_rows, importance_rows = [], [], []
    grouped = defaultdict(list)
    for r in records:
        metric, cpu = r["metrics"], r["cpu_inference"]
        a_wp = baseline[(r["algorithm"], r["train_replica"])]
        if abs((metric["weighted_pearson"] - a_wp) - r["paired_delta_to_A_192"]) > 1e-12:
            raise RuntimeError("saved paired delta mismatch")
        if metric != r["independent_rescore"]:
            raise RuntimeError("saved independent rescore mismatch")
        row = {
            "algorithm": r["algorithm"], "architecture": r["architecture"], "train_replica": r["train_replica"],
            "a_192_global_wp": a_wp, "b_252_global_wp": metric["weighted_pearson"], "b_252_t0_wp": metric["t0"],
            "b_252_t1_wp": metric["t1"], "paired_delta_b_minus_a": r["paired_delta_to_A_192"],
            "train_seconds": r["seconds"], "model_bytes": r["model_bytes"], "parameter_sha256": r["parameters_sha256"],
            "prediction_shape": "x".join(map(str, r["prediction_shape"])), "importance_method": r["importance_method"],
        }
        rows.append(row); grouped[r["algorithm"]].append(row)
        cpu_rows.append({"algorithm": r["algorithm"], "train_replica": r["train_replica"], **cpu})
        importance = load(args.output / f'{r["algorithm"]}_train_{r["train_replica"]}' / "feature_importance.json")["importance"]
        sums = defaultdict(float)
        for name, value in importance.items():
            sums[family(name)] += float(value)
        for label in FAMILY_PREFIXES:
            importance_rows.append({"algorithm": r["algorithm"], "train_replica": r["train_replica"], "family": label, "importance": sums[label], "method": r["importance_method"]})
    write_csv(args.output / "all_model_metrics.csv", rows)
    write_csv(args.output / "cpu_inference.csv", cpu_rows)
    write_csv(args.output / "family_importance.csv", importance_rows)
    means = []
    for algo, values in sorted(grouped.items()):
        means.append({"algorithm": algo, "mean_a_192_global_wp": sum(v["a_192_global_wp"] for v in values)/3,
                      "mean_b_252_global_wp": sum(v["b_252_global_wp"] for v in values)/3,
                      "mean_paired_delta_b_minus_a": sum(v["paired_delta_b_minus_a"] for v in values)/3})
    write_csv(args.output / "algorithm_means.csv", means)
    contract = load(args.output / "experiment_contract.json")
    lines = [
        "# Frozen A-192 versus B-252", "",
        "Status: `completed_verified`. A is the unchanged frozen tie-aware F2-192 manifest; B is exactly A plus RESID(8), LEAD(8), DETREND(4), BOCPD(12), R12/GROUP_PCA_VOLUME(12), and R06/GROUP_PCA_PRICE(16). R11/MICRO4_EVENTS is excluded.", "",
        "All six saved `(636832, 2)` predictions were independently rescored from disk. The metric is the canonical global weighted Pearson: mean of the two target-wise clipped correlations over all 32 dev sequences after warm-up 99.", "",
        "## Per-model metrics", "",
        "| Model | Replica | A-192 WP | B-252 WP | B t0 | B t1 | B − A |", "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(f'| {r["algorithm"]} | {r["train_replica"]} | {r["a_192_global_wp"]:.12f} | {r["b_252_global_wp"]:.12f} | {r["b_252_t0_wp"]:.12f} | {r["b_252_t1_wp"]:.12f} | {r["paired_delta_b_minus_a"]:+.12f} |')
    lines += ["", "## Algorithm means", "", "| Model | mean A-192 WP | mean B-252 WP | mean paired B − A |", "|---|---:|---:|---:|"]
    for r in means:
        lines.append(f'| {r["algorithm"]} | {r["mean_a_192_global_wp"]:.12f} | {r["mean_b_252_global_wp"]:.12f} | {r["mean_paired_delta_b_minus_a"]:+.12f} |')
    lines += ["", "## Artifacts and reproducibility", "",
              "- Ordered schema: 252 unique columns; the six B families add 60 columns to frozen A-192.",
              "- Each replica has train-only fitted parameters and SHA-256 provenance in `parameters_train_*.json`.",
              "- `all_model_metrics.csv`, `algorithm_means.csv`, and `cpu_inference.csv` contain machine-readable scores, timings, model sizes, and full feature-generation-plus-prediction CPU latencies.",
              "- `family_importance.csv` summarizes family importance. CatBoost uses `PredictionValuesChange`; XGBoost uses persisted native tree split counts.",
              "- `R06_R11_CORRECTION.md` records the corrected identities without altering historical metrics.",
              "", f'Contract split SHA-256: `{contract["split_sha256"]}`.']
    (args.output / "FINAL_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (args.output / "report_manifest.json").write_text(json.dumps({"status": "completed_verified", "records": len(rows), "means": means, "csv": ["all_model_metrics.csv", "algorithm_means.csv", "cpu_inference.csv", "family_importance.csv"], "report": "FINAL_REPORT.md"}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
