"""Create a read-only inventory of HFT MICRO ``.f32`` matrices.

The tool deliberately does not open matrix contents and never modifies the
scanned worktree.  Classification is conservative: a path named in a live
command is ACTIVE, and every other matrix is NEEDS_REVIEW until a later
approved cleanup manifest records its dependencies and recovery route.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

GIB = 1024**3


def read_json(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def provenance(root: Path, wave_dir: Path) -> tuple[str | None, str | None]:
    manifest = wave_dir / "experiment_manifest.json"
    if not manifest.is_file():
        return None, None
    data = read_json(manifest)
    return str(manifest), data.get("experiment")


def run_name(relative: Path) -> str | None:
    parts = relative.parts
    try:
        return parts[parts.index("runs") + 1]
    except (ValueError, IndexError):
        return None


def classify(path: Path, active_paths: tuple[Path, ...]) -> tuple[str, str, list[str]]:
    active = [str(root) for root in active_paths if path.is_relative_to(root)]
    if active:
        return (
            "ACTIVE",
            "A live Python command references this output tree; "
            "no recovery or deletion action is safe.",
            active,
        )
    return (
        "NEEDS_REVIEW",
        "No live dependency was observed, but the audit has no approved recovery/dependency proof.",
        [],
    )


def write_report(records: list[dict], output: Path, root: Path, processes: list[dict]) -> None:
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for record in records:
        groups[(record["classification"], record["wave"] or "unknown")].append(record)
    lines = [
        "# HFT MICRO `.f32` audit",
        "",
        f"Snapshot: `{datetime.now(UTC).isoformat()}`.",
        f"Scanned root: `{root}`.",
        "",
        "This is a read-only inventory. `ACTIVE` comes from observed command-line paths; "
        "absence of an open handle is not proof that a matrix is disposable.",
        "",
        "| Classification | Wave/output | Files | GiB |",
        "|---|---:|---:|---:|",
    ]
    for status in ("ACTIVE", "RESUMABLE", "SAFE_TO_DELETE", "NEEDS_REVIEW"):
        matching = [(wave, items) for (kind, wave), items in groups.items() if kind == status]
        if not matching:
            lines.append(f"| {status} | — | 0 | 0.00 |")
            continue
        for wave, items in sorted(matching):
            total = sum(item["size_bytes"] for item in items)
            lines.append(f"| {status} | {wave} | {len(items)} | {total / GIB:.2f} |")
    active_count = sum(record["classification"] == "ACTIVE" for record in records)
    review_count = sum(record["classification"] == "NEEDS_REVIEW" for record in records)
    if active_count == len(records):
        cleanup_decision = (
            "Every remaining `.f32` is in a live output tree and is retained as `ACTIVE`; "
            "none is eligible for cleanup."
        )
    elif review_count:
        cleanup_decision = (
            "No current `.f32` is listed as `SAFE_TO_DELETE`; records without a concrete "
            "recovery/dependency proof remain `NEEDS_REVIEW`."
        )
    else:
        cleanup_decision = "No current `.f32` is listed as `SAFE_TO_DELETE`."
    lines.extend(
        [
            "",
            "## Cleanup decision",
            "",
            cleanup_decision,
            "",
            "## Root cause and minimal follow-up",
            "",
            "Storage grows from persistent float32 memmaps in `prepared/` directories. "
            "Wave 4 removes completed prepared data. Older waves and interrupted runs retain it. "
            "After this job completes, add a shared helper: write completion metadata and "
            "remove only the run's regenerable matrices after prediction, checkpoint, metrics and "
            "provenance are verified. Do not retrofit or alter the active runner in this audit.",
            "",
            "Detailed entries are in `f32_inventory.json` and `f32_inventory.csv`.",
        ]
    )
    if processes:
        lines.extend(["", "## Observed processes", ""])
        for process in processes:
            lines.append(
                f"- PID `{process.get('ProcessId')}` started `{process.get('CreationDate')}`: "
                f"`{process.get('CommandLine')}`"
            )
    (output / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, required=True, help="Existing outputs/hft_micro directory"
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--active-path",
        type=Path,
        action="append",
        default=[],
        help="Output tree referenced by a verified live process; may be supplied more than once.",
    )
    parser.add_argument(
        "--process-snapshot",
        type=Path,
        help="JSON array from a read-only process inspection; copied into the audit output.",
    )
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    if root.name != "hft_micro" or root.parent.name != "outputs":
        raise SystemExit("--root must be an existing outputs/hft_micro directory")
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    active_paths = tuple(path.resolve(strict=True) for path in args.active_path)
    processes: list[dict] = []
    if args.process_snapshot:
        value = json.loads(args.process_snapshot.read_text(encoding="utf-8-sig"))
        processes = value if isinstance(value, list) else []
        (output / "process_snapshot.json").write_text(
            json.dumps(processes, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    records: list[dict] = []
    for path in sorted(root.rglob("*.f32")):
        relative = path.relative_to(root)
        wave = relative.parts[0] if relative.parts else None
        wave_dir = root / wave if wave else root
        manifest, experiment_id = provenance(root, wave_dir)
        status, rationale, dependencies = classify(path, active_paths)
        stat = path.stat()
        records.append(
            {
                "path": str(path),
                "relative_path": str(relative),
                "size_bytes": stat.st_size,
                "size_gib": round(stat.st_size / GIB, 6),
                "created_utc": datetime.fromtimestamp(stat.st_ctime, UTC).isoformat(),
                "modified_utc": datetime.fromtimestamp(stat.st_mtime, UTC).isoformat(),
                "wave": wave,
                "run": run_name(relative),
                "purpose": "float32 memmap intermediate"
                if "prepared" in relative.parts
                else "float32 intermediate",
                "experiment_id": experiment_id,
                "provenance_manifest": manifest,
                "preprocessing": "unknown; inspect run metadata before cleanup",
                "deterministic_recovery": "not established by this audit",
                "classification": status,
                "classification_rationale": rationale,
                "observed_active_dependencies": dependencies,
                "completed_artifacts": "not independently verified by this audit",
            }
        )
    (output / "f32_inventory.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "scanned_root": str(root),
                "generated_utc": datetime.now(UTC).isoformat(),
                "file_count": len(records),
                "total_bytes": sum(record["size_bytes"] for record in records),
                "records": records,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    fields = list(records[0]) if records else ["path"]
    with (output / "f32_inventory.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for record in records:
            row = record.copy()
            row["observed_active_dependencies"] = json.dumps(row["observed_active_dependencies"])
            writer.writerow(row)
    write_report(records, output, root, processes)
    print(
        f"inventoried {len(records)} files, {sum(r['size_bytes'] for r in records) / GIB:.2f} GiB"
    )


if __name__ == "__main__":
    main()
