"""Build the compact, independently verifiable joint-inference ZIP."""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np

from verify_joint_inference_package import calculate_metrics


ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "participants/nikita/data/outputs/joint_inference_study"
PACKAGE = OUT / "joint_inference_study"
ZIP = OUT.parent / "joint_inference_study_compact.zip"
CACHE = OUT / "local_cache"
A_MODEL = OUT.parent / "boosting_potential_study/weighted_capacity_train3/model_multioutput.json"
B_DIR = ROOT / ".worktrees/boosting-optuna-search/outputs/feature_ab_36_combo_b252/xgboost_train_3"


def copy(source: Path, relative: str) -> None:
    destination = PACKAGE / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_sample(config: dict) -> dict[str, np.ndarray]:
    fields = {name: [] for name in ("seq_ix", "step_in_seq", "target", "onnx", "a", "b", "router")}
    route_names = None
    for seq_ix in config["split"]["verification_sequences"]:
        with np.load(CACHE / "onnx" / f"seq_{seq_ix}.npz", allow_pickle=False) as onnx, np.load(
            CACHE / "boost" / f"seq_{seq_ix}.npz", allow_pickle=False
        ) as boost:
            scored = np.flatnonzero(onnx["is_scored"])
            take = scored[np.linspace(0, len(scored) - 1, min(100, len(scored)), dtype=np.int64)]
            fields["seq_ix"].append(onnx["seq_ix"][take].copy())
            fields["step_in_seq"].append(onnx["step_in_seq"][take].copy())
            fields["target"].append(onnx["targets"][take].copy())
            fields["onnx"].append(onnx["prediction"][take].copy())
            fields["a"].append(boost["a_prediction"][take].copy())
            fields["b"].append(boost["b_prediction"][take].copy())
            fields["router"].append(onnx["router"][take].copy())
            route_names = onnx["router_names"].copy()
    return {**{name: np.concatenate(parts) for name, parts in fields.items()}, "router_names": route_names}


def main() -> None:
    required = [
        OUT / "REPORT.md",
        OUT / "solution_config.json",
        OUT / "quality_summary.json",
        OUT / "benchmark.json",
        OUT / "mask_audit.json",
        A_MODEL,
        B_DIR / "model_multioutput.json",
        ROOT / "data/baseline/baseline.onnx",
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise SystemExit(f"missing inputs: {missing}")
    if PACKAGE.exists():
        shutil.rmtree(PACKAGE)
    PACKAGE.mkdir(parents=True)

    copy(OUT / "REPORT.md", "README.md")
    copy(ROOT / "participants/nikita/JOINT_INFERENCE_STUDY_DESIGN.md", "method/DESIGN.md")
    copy(ROOT / "participants/nikita/scripts/joint_inference_solution.py", "solution/joint_inference_solution.py")
    copy(ROOT / "participants/nikita/scripts/joint_inference_study.py", "reproduction/joint_inference_study.py")
    copy(ROOT / "participants/nikita/scripts/verify_joint_inference_package.py", "verify.py")
    copy(OUT / "quality_summary.json", "metrics/quality_summary.json")
    copy(OUT / "benchmark.json", "metrics/benchmark.json")
    copy(OUT / "mask_audit.json", "metrics/mask_audit.json")
    for table in sorted((OUT / "tables").glob("*.csv")):
        copy(table, f"tables/{table.name}")
    copy(ROOT / "data/baseline/baseline.onnx", "models/baseline.onnx")
    copy(A_MODEL, "models/weighted_f2_192.json")
    copy(B_DIR / "model_multioutput.json", "models/b_252.json")
    copy(B_DIR / "feature_importance.json", "models/b_252_feature_importance.json")
    copy(B_DIR / "metrics.json", "models/b_252_training_metrics.json")

    config = json.loads((OUT / "solution_config.json").read_text(encoding="utf-8"))
    config["models"] = {
        "onnx": "models/baseline.onnx",
        "a": "models/weighted_f2_192.json",
        "a_iteration_range": [0, 600],
        "b": "models/b_252.json",
    }
    (PACKAGE / "config").mkdir()
    (PACKAGE / "config/solution_config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")

    sample = build_sample(config)
    (PACKAGE / "evidence").mkdir()
    np.savez_compressed(PACKAGE / "evidence/verification_sample.npz", **sample)
    sample_metrics = calculate_metrics(sample, config)
    (PACKAGE / "evidence/sample_metrics.json").write_text(
        json.dumps(sample_metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    provenance = {
        "status": "complete",
        "main_models_trained_in_this_study": False,
        "a_model_usage": "first 600 trees of the saved 900-tree weighted F2-192 model",
        "a_control_replay_max_abs_error": 0.0,
        "b_control_replay_max_abs_error": 0.0,
        "online_f2_control_max_abs_error": 0.0,
        "versions": {
            "quality_python": "3.10.5",
            "benchmark_python": "3.11.17",
            "numpy_quality": "1.26.4",
            "numpy_benchmark": "2.4.6",
            "onnxruntime": "1.31.0",
            "xgboost": "2.1.4",
        },
    }
    (PACKAGE / "config/provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    (PACKAGE / "requirements.txt").write_text(
        "numpy>=1.26,<3\nonnxruntime==1.31.0\nxgboost==2.1.4\n# benchmark only\npyarrow>=15\npsutil>=5\n",
        encoding="utf-8",
    )

    files = sorted(path for path in PACKAGE.rglob("*") if path.is_file() and path.name != "manifest.json")
    manifest = {
        "package": "joint_inference_study",
        "status": "complete",
        "sample_rows": int(len(sample["target"])),
        "sha256": {path.relative_to(PACKAGE).as_posix(): sha256(path) for path in files},
    }
    (PACKAGE / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    if ZIP.exists():
        ZIP.unlink()
    with zipfile.ZipFile(ZIP, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for path in sorted(PACKAGE.rglob("*")):
            if path.is_file():
                archive.write(path, Path(PACKAGE.name) / path.relative_to(PACKAGE))
    print(json.dumps({"status": "complete", "zip": str(ZIP), "bytes": ZIP.stat().st_size, "sample_rows": len(sample["target"])}))


if __name__ == "__main__":
    main()
