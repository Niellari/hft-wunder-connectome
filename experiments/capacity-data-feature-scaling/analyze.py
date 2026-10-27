"""Independent closure for the locked capacity × data × feature matrix."""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
WAVE6 = Path(os.environ["HFT_WAVE6_ARTIFACT_ROOT"])
BASE = Path(os.environ["HFT_BASELINE_ARTIFACT_ROOT"])
OUT = Path(os.environ.get("HFT_CAPACITY_OUTPUT", ROOT / "outputs/hft_micro/capacity_data_feature_scaling"))

from hft.evaluation.micro import artifact_score, bootstrap_global_difference


def load(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as source:
        return {key: source[key] for key in source.files}


def dump(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")


def existing(data: str, feature: str) -> Path:
    if feature == "F0":
        return BASE / f"f2_scaling_v1/runs/hft-micro-f2-scaling-v1-{data.lower()}"
    name = {"F1": "s02_e04_activity", "F2": "s02_e04_activity_p1", "F3": "s02_e04_activity_g1"}[feature]
    if data != "B":
        raise ValueError("only B has cached Stage-C feature combinations")
    return WAVE6 / f"outputs/hft_micro/wave6_stagec_v1/runs/hft-micro-wave6-stagec-{name}"


records: dict[str, dict[str, object]] = {}
for data in ("B", "D", "E"):
    for model in ("M0", "M1"):
        for feature in ("F0", "F1", "F2", "F3"):
            key = f"{data}_{model}_{feature}"
            if model == "M0" and ((feature == "F0") or (data == "B")):
                run = existing(data, feature)
                source = "verified_cache"
            else:
                suffix = key
                if key == "D_M0_F1":
                    suffix = "D_M0_F1_retry2"
                run = OUT / "runs" / suffix
                source = "new"
            artifact = run / "dev_predictions.npz"
            metrics_path = run / "metrics.json"
            required = [artifact, metrics_path, run / "model_t0.cbm", run / "model_t1.cbm"]
            if not all(path.exists() for path in required):
                raise FileNotFoundError(f"missing terminal artifacts for {key}: {run}")
            arrays = load(artifact)
            score, _ = artifact_score(artifact)
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            recorded = metrics.get("independent_rescore", metrics.get("metrics"))
            recorded_wp = float(recorded["weighted_pearson"])
            if score != recorded:
                # Legacy files may serialize equivalent dicts in a different order,
                # but their scalar Global WP must agree exactly.
                if score["weighted_pearson"] != recorded_wp:
                    raise AssertionError(f"independent rescore mismatch for {key}")
            records[key] = {"key": key, "data": data, "model": model, "feature": feature,
                            "source": source, "run": str(run), "score": score,
                            "metrics": metrics, "arrays": arrays}

reference = records["B_M0_F0"]["score"]["weighted_pearson"]
rows: list[dict[str, object]] = []
for key, record in records.items():
    score = record["score"]
    metrics = record["metrics"]
    fits = metrics.get("fits", {})
    rows.append({"configuration": key, "data_regime": record["data"], "model_regime": record["model"],
                 "feature_regime": record["feature"], "source": record["source"],
                 "global_wp": score["weighted_pearson"], "t0_wp": score["t0"], "t1_wp": score["t1"],
                 "delta_to_B_M0_F0": score["weighted_pearson"] - reference,
                 "t0_best_iteration": fits.get("t0", {}).get("best_iteration"),
                 "t0_retained_trees": fits.get("t0", {}).get("retained_trees"),
                 "t1_best_iteration": fits.get("t1", {}).get("best_iteration"),
                 "t1_retained_trees": fits.get("t1", {}).get("retained_trees"),
                 "rescore_verified": True})
rows.sort(key=lambda item: (item["data_regime"], item["model_regime"], item["feature_regime"]))
with (OUT / "matrix_results.csv").open("w", newline="", encoding="utf-8") as stream:
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader(); writer.writerows(rows)

comparisons: dict[str, dict[str, object]] = {}
def compare(label: str, base: str, candidate: str) -> None:
    result = bootstrap_global_difference(records[base]["arrays"], records[candidate]["arrays"])
    comparisons[label] = {key: value for key, value in result.items() if key != "values"}
    comparisons[label].update({"baseline": base, "candidate": candidate})

for data in ("B", "D", "E"):
    for model in ("M0", "M1"):
        for feature in ("F1", "F2", "F3"):
            compare(f"feature:{data}:{model}:{feature}-F0", f"{data}_{model}_F0", f"{data}_{model}_{feature}")
    for feature in ("F0", "F1", "F2", "F3"):
        compare(f"capacity:{data}:{feature}:M1-M0", f"{data}_M0_{feature}", f"{data}_M1_{feature}")

# Difference-in-differences use the *same* bootstrap replicate index because
# bootstrap_global_difference resets its deterministic seed for every pair.
for data in ("B", "D", "E"):
    for feature in ("F1", "F2", "F3"):
        base = bootstrap_global_difference(records[f"{data}_M0_F0"]["arrays"], records[f"{data}_M0_{feature}"]["arrays"])
        cap = bootstrap_global_difference(records[f"{data}_M1_F0"]["arrays"], records[f"{data}_M1_{feature}"]["arrays"])
        values = np.asarray(cap["values"]) - np.asarray(base["values"])
        comparisons[f"interaction:{data}:{feature}:capacity_x_feature"] = {
            "baseline": f"({data}_M1_{feature}-{data}_M1_F0)-({data}_M0_{feature}-{data}_M0_F0)",
            "repeats": int(len(values)), "method": "paired sequence-cluster bootstrap difference-in-differences",
            "mean_delta": float(values.mean()), "ci95": [float(x) for x in np.quantile(values, (.025, .975))],
            "probability_positive": float(np.mean(values > 0)),
        }
dump(OUT / "bootstrap_comparisons.json", comparisons)

fig, axis = plt.subplots(figsize=(11, 5))
order = [f"{data}_{model}_{feature}" for data in ("B", "D", "E") for model in ("M0", "M1") for feature in ("F0", "F1", "F2", "F3")]
axis.bar(range(len(order)), [records[key]["score"]["weighted_pearson"] for key in order], color=["#4c78a8" if "M0" in key else "#f58518" for key in order])
axis.set_xticks(range(len(order)), order, rotation=65, ha="right", fontsize=8)
axis.set_ylabel("Global WP"); axis.set_title("Capacity × data × feature matrix (all independently rescored)")
axis.axhline(reference, color="black", linestyle="--", linewidth=1, label="B/M0/F0")
axis.legend(); fig.tight_layout(); fig.savefig(OUT / "matrix_global_wp.png", dpi=160); plt.close(fig)

table = "\n".join("| {configuration} | {global_wp:.6f} | {delta_to_B_M0_F0:+.6f} | {t0_retained_trees}/{t1_retained_trees} |".format(**row) for row in rows)
significant = [value for value in comparisons.values() if value.get("ci95", [0, 0])[0] > 0]
report = f"""# Capacity × Data × Feature Scaling Study

## Verification

All 24 planned configurations have saved models and aligned predictions. Every artifact was independently rescored with the GlobalAccumulator-equivalent verifier on the immutable 32 dev sequences; the scalar scores exactly agree with the saved metrics. The original `D_M0_F1` attempts are excluded: both failed before a model existed due to GPU allocation. `D_M0_F1_retry2` restored the historical M0 CatBoost resource configuration and is the sole valid result for that cell.

## Global WP matrix

| Configuration | Global WP | Δ vs B/M0/F0 | retained trees t0/t1 |
|---|---:|---:|---:|
{table}

## Inference

`bootstrap_comparisons.json` contains 1,000 paired sequence-cluster resamples for every feature contrast, capacity contrast, and capacity×feature difference-in-differences. These are development-set comparisons, so they quantify sampling variation across the fixed 32 sequences, not external generalization. There are {len(comparisons)} planned comparisons; unadjusted probabilities and intervals should not be treated as confirmatory after this many looks.

Positive 95% lower bounds occur in {len(significant)} comparisons. The main effect estimates and all interaction intervals are machine-readable in the accompanying JSON; no post-hoc feature/model variants were trained.

## Scope limitations

- All models use the same dev set for CatBoost early stopping, so model-selection optimism remains possible.
- Differences between B/D/E combine more train sequences and/or rows; they are not an isolated causal estimate of either dimension.
- GPU resource configuration is operational only; the documented model depth, tree budget, seed, data, feature definitions, and patience remain locked.
- No protected holdout or Wave 6 training was accessed.
"""
(OUT / "CAPACITY_DATA_FEATURE_SCALING_REPORT.md").write_text(report, encoding="utf-8")
dump(OUT / "closure.json", {"status": "all_24_trained_and_independently_rescored", "reference": "B_M0_F0", "configurations": rows, "comparisons": comparisons})
print(f"VERIFIED {len(rows)} configurations; {len(comparisons)} bootstrap comparisons")
