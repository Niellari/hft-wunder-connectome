"""Participant series publication gate using the shared research preflight."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
REGISTRY = ROOT / "participants/bogdan/registry"
sys.path.insert(0, str(ROOT / "research/experiment_registry"))
from publish_research import validate  # noqa: E402

sys.path.insert(0, str(ROOT))
from participants.bogdan.src.evaluation.registry import generate_outputs, load_runs, validate_runs  # noqa: E402


def status() -> list[dict]:
    runs = load_runs(REGISTRY / "runs.jsonl")
    validate_runs(runs)
    published = (
        subprocess.run(
            ["git", "-C", str(ROOT), "merge-base", "--is-ancestor", "HEAD", "origin/bogdanchik"],
            check=False,
        ).returncode
        == 0
    )
    rows = json.loads((REGISTRY / "series.json").read_text(encoding="utf-8"))
    for row in rows:
        row["publication_status"] = (
            "published"
            if published
            else "completed_unpublished"
            if row["completed_runs"]
            else "blocked"
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--dry-run", action="store_true")
    modes.add_argument("--apply", action="store_true")
    modes.add_argument("--status", action="store_true")
    parser.add_argument("--series", help="completed series to publish")
    args = parser.parse_args()
    generate_outputs(REGISTRY, ROOT / "participants/bogdan/RESULTS.md")
    rows = status()
    if args.status:
        print(json.dumps(rows, ensure_ascii=False, indent=2))
        return
    if not args.series:
        raise SystemExit("--series is required for --dry-run or --apply")
    selected = next((row for row in rows if row["series_id"] == args.series), None)
    if not selected or not selected["completed_runs"]:
        raise SystemExit("series has no verified completed runs")
    plan = validate(ROOT, "bogdanchik", required_participant=True)
    payload = {"series": args.series, "mode": "dry-run" if args.dry_run else "apply", **plan}
    if args.dry_run:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return
    subprocess.run(
        [sys.executable, str(ROOT / "research/experiment_registry/publish_research.py"), "--apply"],
        cwd=ROOT,
        check=True,
    )


if __name__ == "__main__":
    main()
