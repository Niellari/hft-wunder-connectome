import json
import os
import subprocess
import sys
from pathlib import Path

import pytest


def test_train_validate_evaluate_commands(write_sequences, tmp_path):
    train = write_sequences("train.parquet", ids=(11,), scored=False)
    valid = write_sequences("valid.parquet", ids=(22,))
    artifact = tmp_path / "artifact"
    reports = [tmp_path / "validate.json", tmp_path / "evaluate.json"]
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    common = [
        f"project_root={tmp_path.as_posix()}",
        f"data.train={train.name}",
        f"data.valid={valid.name}",
        "model.hidden_size=2",
        "model.num_layers=1",
        "training.chunk_length=10000",
        "data.max_sequences=1",
        "data.validation_during_fit=false",
        "outputs.artifact=artifact",
        "hydra.run.dir=hydra",
    ]
    root = Path(__file__).resolve().parents[1]
    for task, extra in [
        ("train", []),
        ("validate", ["outputs.report=validate.json"]),
        ("evaluate", ["outputs.report=evaluate.json"]),
    ]:
        result = subprocess.run(
            [sys.executable, "-m", f"hft.scripts.{task}.{task}", *common, *extra],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
            timeout=90,
        )
        assert result.returncode == 0, result.stdout + result.stderr
    assert (artifact / "manifest.json").exists()
    scores = [json.loads(p.read_text())["weighted_pearson"] for p in reports]
    assert scores[0] == scores[1]
    assert root.exists()


def test_existing_report_is_not_overwritten(tmp_path):
    from hft.configuration import compose_notebook_config
    from hft.scripts.workflows import evaluate_from_config

    root = Path(__file__).resolve().parents[1]
    cfg = compose_notebook_config(root / "src/hft/configs", "workflow", project_root=tmp_path)
    cfg.outputs.report = "report.json"
    report = tmp_path / "report.json"
    report.write_text("user content")
    with pytest.raises(FileExistsError):
        evaluate_from_config(cfg)
    assert report.read_text() == "user content"
