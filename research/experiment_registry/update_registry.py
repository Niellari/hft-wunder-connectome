"""Run one durable, incremental registry update from the local Git remote."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path


def atomic_json(path: Path, value: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def read_jsonl(path: Path) -> list[dict[str, object]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def is_result_candidate(path: str) -> bool:
    name = path.lower()
    return name.endswith(".ipynb") or any(token in name for token in ("report", "metric", "result"))


def main() -> None:
    parser = argparse.ArgumentParser()
    root = Path(__file__).resolve().parent
    parser.add_argument("--registry", type=Path, default=root)
    args = parser.parse_args()
    registry = args.registry.resolve()
    stamp = datetime.now(UTC).replace(microsecond=0).strftime("%Y%m%dT%H%M%SZ")
    history, errors = registry / "history", registry / "errors"
    history.mkdir(exist_ok=True); errors.mkdir(exist_ok=True)
    state = registry / "github_state.json"
    report = registry / ".change_report.json"
    new_state = registry / ".new_github_state.json"
    try:
        subprocess.run([sys.executable, str(registry / "check_github_changes.py"), "--manifest", str(state), "--new-manifest", str(new_state), "--report", str(report)], check=True)
        payload = json.loads(report.read_text(encoding="utf-8"))
        records = read_jsonl(registry / "records.jsonl")
        known = {(str(item["source"]["commit"]), path) for item in records for path in item["source"]["paths"]}
        queue_path = registry / "NEEDS_REVIEW.jsonl"; queue = read_jsonl(queue_path)
        queued = {(str(item["source_commit"]), str(item["path"])) for item in queue}
        added = []
        for branch in payload["branch_candidates"]:
            for path in branch["ml_result_candidates"]:
                key = (branch["new_head"], path)
                if key in known or key in queued or not is_result_candidate(path):
                    continue
                added.append({"review_id": f"review:{branch['new_head'][:12]}:{path}", "detected_at_utc": payload["checked_at_utc"], "source_commit": branch["new_head"], "branch": branch["name"], "path": path, "reason": "Potential ML result needs human extraction; no structured metrics were inferred.", "status": "NEEDS_REVIEW"})
        if added:
            queue_path.open("a", encoding="utf-8").write("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in added))
        if payload["branch_candidates"] or payload["pull_request_changes"]:
            subprocess.run([sys.executable, str(registry / "build_index.py")], check=True)
        atomic_json(history / f"{stamp}.json", {**payload, "needs_review_added": len(added)})
        new_state.replace(state)
        atomic_json(registry / "status.json", {"last_success_utc": payload["checked_at_utc"], "last_error": None, "history_file": f"history/{stamp}.json", "needs_review_added": len(added)})
        print(json.dumps({"status": "success", "needs_review_added": len(added), "history": f"history/{stamp}.json"}))
    except Exception as error:
        previous_status = json.loads((registry / "status.json").read_text(encoding="utf-8")) if (registry / "status.json").exists() else {}
        atomic_json(errors / f"{stamp}.json", {"time_utc": datetime.now(UTC).replace(microsecond=0).isoformat(), "error": str(error)})
        atomic_json(registry / "status.json", {"last_success_utc": previous_status.get("last_success_utc"), "last_error": str(error), "error_file": f"errors/{stamp}.json"})
        raise
    finally:
        for temporary in (report, new_state):
            temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
