"""Read-only incremental GitHub change detector for the experiment registry."""
from __future__ import annotations

import argparse
import json
import re
import subprocess
from datetime import UTC, datetime
from pathlib import Path


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], text=True, encoding="utf-8", errors="replace").strip()


def remote_refs(remote: str, pattern: str) -> dict[str, str]:
    output = git("ls-remote", remote, pattern)
    return {ref: sha for sha, ref in (line.split("\t", 1) for line in output.splitlines() if line)}


def fetch_ref(remote: str, ref: str) -> None:
    """Fetch one changed remote ref so local log/diff inspect its actual commit."""
    subprocess.check_call(["git", "fetch", "--no-tags", remote, ref])


def changed_paths(old: str, new: str) -> tuple[list[str], list[dict[str, str]]]:
    if not old:
        return [], []
    paths = git("diff", "--name-only", old, new).splitlines()
    commits = []
    for line in git("log", "--format=%H%x09%s", f"{old}..{new}").splitlines():
        sha, subject = line.split("\t", 1)
        commits.append({"sha": sha, "subject": subject})
    return paths, commits


def is_ml_candidate(path: str) -> bool:
    name = path.lower()
    return (
        name.startswith("research/")
        or name.startswith("participants/") and any(token in name for token in ("notebook", "config", "metric", "result", "report", "experiment"))
        or name.startswith("src/hft/models/")
        or name.endswith(".ipynb")
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--new-manifest", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--remote", default="origin")
    args = parser.parse_args()
    previous = json.loads(args.manifest.read_text(encoding="utf-8"))
    branches = {ref.removeprefix("refs/heads/"): sha for ref, sha in remote_refs(args.remote, "refs/heads/*").items()}
    pull_refs = remote_refs(args.remote, "refs/pull/*/head") | remote_refs(args.remote, "refs/pull/*/merge")
    previous_heads = previous.get("branch_heads", {})
    candidates = []
    for branch, new in sorted(branches.items()):
        old = previous_heads.get(branch, "")
        if old == new:
            continue
        fetch_ref(args.remote, f"refs/heads/{branch}")
        paths, commits = changed_paths(str(old), new)
        significant = [path for path in paths if is_ml_candidate(path)]
        candidates.append({"kind": "branch", "name": branch, "old_head": old or None, "new_head": new, "commits": commits, "changed_paths": paths, "ml_result_candidates": significant})
    previous_prs = previous.get("pull_requests", {})
    current_prs: dict[str, dict[str, str]] = {}
    for ref, sha in pull_refs.items():
        match = re.fullmatch(r"refs/pull/(\d+)/(head|merge)", ref)
        if match:
            current_prs.setdefault(match.group(1), {})[match.group(2)] = sha
    pr_changes = []
    for number, value in sorted(current_prs.items(), key=lambda item: int(item[0])):
        prior = previous_prs.get(number, {})
        if prior.get("head") == value.get("head") and prior.get("merge") == value.get("merge"):
            continue
        paths: list[str] = []
        commits: list[dict[str, str]] = []
        if prior.get("head") and value.get("head"):
            fetch_ref(args.remote, f"refs/pull/{number}/head")
            paths, commits = changed_paths(str(prior["head"]), value["head"])
        pr_changes.append({"number": number, "previous": prior or None, "current": value, "commits": commits, "changed_paths": paths, "ml_result_candidates": [path for path in paths if is_ml_candidate(path)]})
    new_manifest = {**previous, "checked_at_utc": datetime.now(UTC).replace(microsecond=0).isoformat(), "branch_heads": branches, "pull_requests": {**previous_prs, **current_prs}}
    report = {"format_version": 1, "repository": previous.get("repository"), "previous_checked_at_utc": previous.get("checked_at_utc"), "checked_at_utc": new_manifest["checked_at_utc"], "branch_candidates": candidates, "pull_request_changes": pr_changes, "note": "The script fetches only changed remote refs into Git metadata and reads their history/diffs; it never checks out, modifies source files, commits, or pushes."}
    args.new_manifest.write_text(json.dumps(new_manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {len(candidates)} changed-branch candidates and {len(pr_changes)} PR changes")


if __name__ == "__main__":
    main()
