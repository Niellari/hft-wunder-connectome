"""Safely dry-run or execute an explicitly approved `.f32` cleanup manifest."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

GIB = 1024**3
PROTECTED_PARTS = {"predictions", "checkpoint", "checkpoints", "models", "manifests", "source"}


def load_manifest(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or value.get("schema_version") != 1:
        raise ValueError("approved manifest must be an object with schema_version=1")
    return value


def eligible_entries(manifest: dict) -> list[tuple[Path, int]]:
    root = Path(manifest["artifact_root"]).resolve(strict=True)
    if root.name != "hft_micro" or root.parent.name != "outputs":
        raise ValueError("artifact_root must be an existing outputs/hft_micro directory")
    result: list[tuple[Path, int]] = []
    for entry in manifest.get("artifacts", []):
        path = Path(entry["path"]).resolve(strict=True)
        if not path.is_relative_to(root):
            raise ValueError(f"refusing path outside artifact_root: {path}")
        if path.suffix.lower() != ".f32" or any(
            part.lower() in PROTECTED_PARTS for part in path.parts
        ):
            raise ValueError(f"refusing protected or non-f32 path: {path}")
        if entry.get("classification") != "SAFE_TO_DELETE" or entry.get("dependencies") != []:
            raise ValueError(f"entry is not explicitly safe: {path}")
        expected = int(entry["size_bytes"])
        if path.stat().st_size != expected:
            raise ValueError(f"size changed since approval: {path}")
        expected_mtime_ns = entry.get("modified_time_ns")
        if expected_mtime_ns is not None and path.stat().st_mtime_ns != int(expected_mtime_ns):
            raise ValueError(f"mtime changed since approval: {path}")
        result.append((path, expected))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--approved-manifest", type=Path, required=True)
    parser.add_argument(
        "--delete", action="store_true", help="Execute deletion after all checks pass"
    )
    args = parser.parse_args()
    entries = eligible_entries(load_manifest(args.approved_manifest))
    mode = "DELETE" if args.delete else "DRY-RUN"
    print(f"{mode}: {len(entries)} explicit SAFE_TO_DELETE artifacts")
    for path, size in entries:
        print(f"{size / GIB:.6f} GiB  {path}")
    if args.delete:
        for path, _ in entries:
            path.unlink()
        print("deletion completed")


if __name__ == "__main__":
    main()
