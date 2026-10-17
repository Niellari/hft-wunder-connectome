"""Small guard for removing regenerable prepared matrices after a verified run."""

from __future__ import annotations

from pathlib import Path

REQUIRED_COMPLETION_ARTIFACTS = (
    "metrics.json",
    "model_t0.cbm",
    "model_t1.cbm",
    "dev_predictions.npz",
)


def cleanup_prepared_f32_after_success(run_dir: Path, *, predictions_verified: bool) -> list[Path]:
    """Delete only run-local ``prepared/*.f32`` after durable result verification.

    Callers must independently rescore saved predictions before passing
    ``predictions_verified=True``. Models, predictions, manifests and any
    non-``.f32`` metadata remain untouched.
    """
    run_dir = run_dir.resolve(strict=True)
    if not predictions_verified:
        raise ValueError("saved predictions have not been independently verified")
    missing = [name for name in REQUIRED_COMPLETION_ARTIFACTS if not (run_dir / name).is_file()]
    if missing:
        raise ValueError(f"run is missing durable completion artifacts: {missing}")
    prepared = run_dir / "prepared"
    if not prepared.is_dir():
        return []
    removed: list[Path] = []
    for path in prepared.glob("*.f32"):
        path.unlink()
        removed.append(path)
    return removed
