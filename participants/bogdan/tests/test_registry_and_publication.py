from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from participants.bogdan.src.evaluation.registry import (  # noqa: E402
    build_series,
    load_runs,
    validate_runs,
)

sys.path.insert(0, str(ROOT / "research/experiment_registry"))
import publish_research  # noqa: E402


def test_registry_has_unique_complete_runs() -> None:
    runs = load_runs(ROOT / "participants/bogdan/registry/runs.jsonl")
    validate_runs(runs)
    assert len(runs) >= 50
    assert len({run["experiment_id"] for run in runs}) == len(runs)


def test_series_generation_is_idempotent() -> None:
    runs = load_runs(ROOT / "participants/bogdan/registry/runs.jsonl")
    metadata = json.loads(
        (ROOT / "participants/bogdan/registry/series_metadata.json").read_text(encoding="utf-8")
    )
    assert build_series(runs, metadata) == build_series(runs, metadata)


def test_status_is_read_only_and_reports_completed_series() -> None:
    result = subprocess.run(
        [sys.executable, "participants/bogdan/scripts/publish_completed.py", "--status"],
        cwd=ROOT,
        text=True,
        capture_output=True,
    )
    assert result.returncode == 0, result.stderr
    rows = json.loads(result.stdout)
    assert any(row["series_id"] == "wave4-v1" for row in rows)
    assert {row["publication_status"] for row in rows} <= {
        "published",
        "completed_unpublished",
        "blocked",
    }


def test_shared_guard_blocks_heavy_artifacts_and_remote_race() -> None:
    assert publish_research.forbidden_paths(["ok.md", "x/model.cbm", "pred.npz"]) == [
        "x/model.cbm",
        "pred.npz",
    ]
    with pytest.raises(RuntimeError, match="remote SHA mismatch"):
        publish_research.verify_remote_sha("expected", "observed")


def test_shared_guard_blocks_dirty_worktree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    records = tmp_path / "research/experiment_registry"
    reports = tmp_path / "research/hft_micro"
    records.mkdir(parents=True)
    reports.mkdir(parents=True)
    (records / "records.jsonl").write_text('{"experiment_id":"x"}\n', encoding="utf-8")
    (reports / "README.md").write_text("x", encoding="utf-8")
    monkeypatch.setattr(publish_research, "git", lambda *_: "dirty")
    with pytest.raises(ValueError, match="clean"):
        publish_research.validate(tmp_path, "bogdanchik")
