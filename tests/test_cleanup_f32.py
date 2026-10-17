from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[1] / "research" / "artifact_audit" / "cleanup_f32.py"
SPEC = importlib.util.spec_from_file_location("artifact_audit_cleanup", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
CLEANUP = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CLEANUP)


def write_manifest(root: Path, artifact: Path, **entry: object) -> Path:
    manifest = {
        "schema_version": 1,
        "artifact_root": str(root),
        "artifacts": [
            {
                "path": str(artifact),
                "size_bytes": artifact.stat().st_size,
                "classification": "SAFE_TO_DELETE",
                "dependencies": [],
                **entry,
            }
        ],
    }
    path = root.parent.parent / "approved.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return path


def test_cleanup_manifest_accepts_only_explicit_safe_f32(tmp_path: Path) -> None:
    root = tmp_path / "outputs" / "hft_micro"
    artifact = root / "wave" / "runs" / "x" / "prepared" / "x_train.f32"
    artifact.parent.mkdir(parents=True)
    artifact.write_bytes(b"data")
    manifest = write_manifest(root, artifact)
    assert CLEANUP.eligible_entries(CLEANUP.load_manifest(manifest)) == [(artifact.resolve(), 4)]


def test_cleanup_manifest_rejects_protected_prediction_path(tmp_path: Path) -> None:
    root = tmp_path / "outputs" / "hft_micro"
    artifact = root / "predictions" / "x.f32"
    artifact.parent.mkdir(parents=True)
    artifact.write_bytes(b"data")
    manifest = write_manifest(root, artifact)
    with pytest.raises(ValueError, match="protected"):
        CLEANUP.eligible_entries(CLEANUP.load_manifest(manifest))


def test_delete_mode_removes_only_synthetic_approved_file(tmp_path: Path) -> None:
    root = tmp_path / "outputs" / "hft_micro"
    artifact = root / "wave" / "runs" / "x" / "prepared" / "x_train.f32"
    artifact.parent.mkdir(parents=True)
    artifact.write_bytes(b"synthetic")
    manifest = write_manifest(root, artifact)
    completed = subprocess.run(
        [sys.executable, str(SCRIPT), "--approved-manifest", str(manifest), "--delete"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "deletion completed" in completed.stdout
    assert not artifact.exists()
