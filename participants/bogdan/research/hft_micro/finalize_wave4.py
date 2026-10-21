"""Validate completed Wave 4 predictions and derive paired control bootstraps."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from participants.bogdan.research.hft_micro.run_f2_decomposition import artifact_score
from participants.bogdan.research.hft_micro.run_f2_scaling import bootstrap_global_difference


RUNS = (
    "t06",
    "t04_signature",
    "t04_leadlag",
    "t04_control",
    "t07_kernels",
    "t07_control",
    "t08_motifs",
    "t08_shuffled",
)
CONTROL_PAIRS = {
    "t04_signature_minus_control": ("t04_control", "t04_signature"),
    "t07_kernels_minus_control": ("t07_control", "t07_kernels"),
    "t08_motifs_minus_shuffled": ("t08_shuffled", "t08_motifs"),
}


def arrays(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as loaded:
        required = {"seq_ix", "step_in_seq", "targets", "predictions", "mask"}
        if set(loaded.files) != required:
            raise ValueError(f"unexpected prediction keys in {path}: {loaded.files}")
        return {key: loaded[key] for key in loaded.files}


def main() -> None:
    root = Path(__file__).resolve().parents[2] / "outputs/hft_micro/wave4_combined_v1"
    runs_root = root / "runs"
    loaded = {name: arrays(runs_root / f"hft-micro-wave4-{name}" / "dev_predictions.npz") for name in RUNS}
    reference = loaded[RUNS[0]]
    scores: dict[str, object] = {}
    for name, current in loaded.items():
        for key in ("seq_ix", "step_in_seq", "targets", "mask"):
            if not np.array_equal(reference[key], current[key]):
                raise AssertionError(f"{name} is not aligned on {key}")
        score, _ = artifact_score(runs_root / f"hft-micro-wave4-{name}" / "dev_predictions.npz")
        stored = json.loads((runs_root / f"hft-micro-wave4-{name}" / "metrics.json").read_text())
        if abs(score["weighted_pearson"] - stored["independent_rescore"]["weighted_pearson"]) > 1e-12:
            raise AssertionError(f"independent rescore mismatch for {name}")
        scores[name] = score
    controls = {
        name: bootstrap_global_difference(loaded[baseline], loaded[candidate])
        for name, (baseline, candidate) in CONTROL_PAIRS.items()
    }
    output = {
        "status": "validated",
        "scored_rows": int(len(reference["seq_ix"])),
        "run_scores": scores,
        "paired_control_bootstraps": controls,
        "alignment_keys": ["seq_ix", "step_in_seq", "targets", "mask"],
    }
    (root / "validation_and_controls.json").write_text(json.dumps(output, indent=2), encoding="utf-8")
    # Keep the Stage 0 registry current without putting large prediction data in it.
    registry_root = root.parent / "preprocessing_stage0_v1"
    registry_path = registry_root / "hypothesis_registry.json"
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    grouped = {
        "T04": ["t04_signature", "t04_leadlag", "t04_control"],
        "T06": ["t06"],
        "T07": ["t07_kernels", "t07_control"],
        "T08": ["t08_motifs", "t08_shuffled"],
    }
    for item in registry["hypotheses"]:
        if item["id"] not in grouped:
            continue
        item["status"] = "completed_wave4"
        item["future_results"] = {
            "protocol": "fixed F2 scaling-B; 512x1024 train rows, 32-sequence dev, seed 42",
            "scores": {name: scores[name]["weighted_pearson"] for name in grouped[item["id"]]},
            "validation": str(root / "validation_and_controls.json"),
        }
    registry_path.write_text(json.dumps(registry, indent=2, ensure_ascii=False), encoding="utf-8")
    state_path = registry_root / "registry_states.jsonl"
    states = [] if not state_path.exists() else state_path.read_text(encoding="utf-8").splitlines()
    existing = {json.loads(line).get("id") for line in states if line.strip()}
    with state_path.open("a", encoding="utf-8") as stream:
        for hypothesis_id, names in grouped.items():
            if hypothesis_id not in existing:
                stream.write(json.dumps({"id": hypothesis_id, "status": "completed_wave4", "results": {name: scores[name]["weighted_pearson"] for name in names}}, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
