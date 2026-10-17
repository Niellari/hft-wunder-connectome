from __future__ import annotations

from pathlib import Path

import pytest

from hft.artifacts import cleanup_prepared_f32_after_success


def completed_run(tmp_path: Path) -> Path:
    run = tmp_path / "run"
    (run / "prepared").mkdir(parents=True)
    for name in ("metrics.json", "model_t0.cbm", "model_t1.cbm", "dev_predictions.npz"):
        (run / name).write_bytes(b"result")
    (run / "prepared" / "x_train.f32").write_bytes(b"matrix")
    (run / "prepared" / "metadata.json").write_text("{}", encoding="utf-8")
    return run


def test_cleanup_only_removes_prepared_f32_after_verification(tmp_path: Path) -> None:
    run = completed_run(tmp_path)
    removed = cleanup_prepared_f32_after_success(run, predictions_verified=True)
    assert [path.name for path in removed] == ["x_train.f32"]
    assert (run / "prepared" / "metadata.json").is_file()
    assert (run / "dev_predictions.npz").is_file()
    assert (run / "model_t0.cbm").is_file()


def test_cleanup_refuses_unverified_predictions(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="independently verified"):
        cleanup_prepared_f32_after_success(completed_run(tmp_path), predictions_verified=False)
