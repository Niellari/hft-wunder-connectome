"""Preflight and publish a reviewed research branch to an allowed remote branch."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

FORBIDDEN_SUFFIXES = {".f32", ".cbm", ".npz", ".parquet", ".pt", ".pth", ".ckpt"}


def git(root: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()


def forbidden_paths(files: list[str]) -> list[str]:
    return [name for name in files if Path(name).suffix.lower() in FORBIDDEN_SUFFIXES]


def verify_remote_sha(expected: str, observed: str) -> None:
    if observed != expected:
        raise RuntimeError(f"remote SHA mismatch: {observed} != {expected}")


def validate(root: Path, target: str, *, required_participant: bool = False) -> dict[str, object]:
    if target == "main":
        raise ValueError("publication to main is forbidden")
    if git(root, "status", "--porcelain"):
        raise ValueError("publication worktree must be clean")
    records = root / "research" / "experiment_registry" / "records.jsonl"
    rows = [json.loads(line) for line in records.read_text(encoding="utf-8").splitlines() if line]
    ids = [row.get("experiment_id") for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate experiment_id in records.jsonl")
    files = git(root, "diff", "--name-only", f"origin/{target}..HEAD").splitlines()
    forbidden = forbidden_paths(files)
    if forbidden:
        raise ValueError(f"forbidden heavy artifacts: {forbidden}")
    required = ["research/hft_micro/README.md", "research/experiment_registry/records.jsonl"]
    if required_participant:
        required += [
            "participants/bogdan/README.md",
            "participants/bogdan/RESULTS.md",
            "participants/bogdan/registry/runs.jsonl",
            "participants/bogdan/registry/series.json",
        ]
    missing = [name for name in required if not (root / name).is_file()]
    if missing:
        raise ValueError(f"missing publication files: {missing}")
    return {
        "target": target,
        "head": git(root, "rev-parse", "HEAD"),
        "files": files,
        "records": len(rows),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", default="bogdanchik")
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.apply == args.dry_run:
        raise SystemExit("choose exactly one of --dry-run or --apply")
    root = Path(__file__).resolve().parents[2]
    git(root, "fetch", "origin", "--prune")
    plan = validate(root, args.target)
    if args.dry_run:
        print(json.dumps({"mode": "dry-run", **plan}, indent=2))
        return
    git(root, "push", "origin", f"HEAD:refs/heads/{args.target}")
    remote = git(root, "ls-remote", "--heads", "origin", args.target).split()[0]
    verify_remote_sha(str(plan["head"]), remote)
    print(json.dumps({"mode": "applied", "remote_sha": remote, **plan}, indent=2))


if __name__ == "__main__":
    main()
