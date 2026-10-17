"""Build an approval manifest only for independently verified old prepared matrices."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

REQUIRED = ("metrics.json", "model_t0.cbm", "model_t1.cbm", "dev_predictions.npz")
ELIGIBLE_WAVES = {"f2_scaling_v1", "wave1_v1", "wave2_v1", "wave3_v1"}


def require_verified_run(run_dir: Path, artifact_score: object) -> dict:
    missing = [name for name in REQUIRED if not (run_dir / name).is_file()]
    if missing:
        raise ValueError(f"missing required completed artifact in {run_dir}: {missing}")
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    if metrics.get("status") != "completed":
        raise ValueError(f"run status is not completed: {run_dir}")
    score, _ = artifact_score(run_dir / "dev_predictions.npz")
    recorded = metrics.get("independent_rescore", metrics.get("metrics"))
    if not isinstance(recorded, dict):
        raise ValueError(f"no comparable score recorded: {run_dir}")
    for key in ("weighted_pearson", "weighted_pearson_t0", "weighted_pearson_t1"):
        if key in recorded and abs(float(score[key]) - float(recorded[key])) > 1e-10:
            raise ValueError(f"prediction score mismatch for {key}: {run_dir}")
    return score


def run_dir_for(path: Path, root: Path) -> Path | None:
    parts = path.relative_to(root).parts
    if "runs" not in parts:
        return None
    index = parts.index("runs")
    return root.joinpath(*parts[: index + 2])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--active-output", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    source_root = args.source_root.resolve(strict=True)
    active_output = args.active_output.resolve(strict=True)
    if root.name != "hft_micro" or root.parent.name != "outputs":
        raise SystemExit("--root must be an outputs/hft_micro directory")
    sys.path[:0] = [str(source_root), str(source_root / "src")]
    from research.hft_micro.run_f2_decomposition import artifact_score  # noqa: PLC0415

    verified: dict[Path, dict] = {}
    candidates: list[dict] = []
    retained: list[dict] = []
    f2_runs: list[Path] = []
    for path in sorted(root.rglob("*.f32")):
        relative = path.relative_to(root)
        wave = relative.parts[0]
        if path.is_relative_to(active_output):
            retained.append({"path": str(path), "reason": "active Wave 4 output"})
            continue
        if wave not in ELIGIBLE_WAVES or "prepared" not in relative.parts:
            retained.append(
                {"path": str(path), "reason": "not a verified run-local prepared matrix"}
            )
            continue
        run_dir = run_dir_for(path, root)
        if run_dir is None:
            retained.append(
                {"path": str(path), "reason": "shared cache requires scaling verification"}
            )
            continue
        if wave == "f2_scaling_v1":
            f2_runs.append(run_dir)
        if run_dir not in verified:
            verified[run_dir] = require_verified_run(run_dir, artifact_score)
        stat = path.stat()
        candidates.append(
            {
                "path": str(path),
                "size_bytes": stat.st_size,
                "modified_time_ns": stat.st_mtime_ns,
                "classification": "SAFE_TO_DELETE",
                "dependencies": [],
                "run_dir": str(run_dir),
                "verified_prediction_score": verified[run_dir],
            }
        )

    # The scaling dev cache is not tied to one run. It is removable only after
    # every scaling run with a prepared matrix has independently verified output.
    scaling_runs = sorted(set(f2_runs))
    if scaling_runs:
        for run_dir in scaling_runs:
            if run_dir not in verified:
                verified[run_dir] = require_verified_run(run_dir, artifact_score)
        for path in sorted((root / "f2_scaling_v1" / "cache").rglob("*.f32")):
            stat = path.stat()
            candidates.append(
                {
                    "path": str(path),
                    "size_bytes": stat.st_size,
                    "modified_time_ns": stat.st_mtime_ns,
                    "classification": "SAFE_TO_DELETE",
                    "dependencies": [],
                    "run_dir": None,
                    "verified_prediction_score": "all scaling runs verified",
                }
            )

    payload = {
        "schema_version": 1,
        "artifact_root": str(root),
        # This script must also run under the active Wave 4 Python 3.10 env.
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),  # noqa: UP017
        "active_output_excluded": str(active_output),
        "artifacts": candidates,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    verification_path = args.output.with_name("cleanup_verification.json")
    verification_path.write_text(
        json.dumps(
            {
                "verified_runs": {str(path): score for path, score in verified.items()},
                "retained": retained,
                "candidate_count": len(candidates),
                "candidate_bytes": sum(item["size_bytes"] for item in candidates),
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"verified {len(verified)} runs; approved {len(candidates)} .f32 files")


if __name__ == "__main__":
    main()
