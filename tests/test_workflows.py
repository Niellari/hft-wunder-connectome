import json
import os
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize("version", ["v2", "v3"])
def test_deeplob_train_validate_workflow(write_sequences, tmp_path, version):
    # Arrange
    from hft.configuration import compose_notebook_config
    from hft.models import load_model
    from hft.scripts.workflows import evaluate_from_config, train_from_config
    from hft.utils import FEATURE_COLUMNS

    root = Path(__file__).resolve().parents[1]
    path = write_sequences(ids=(11,))
    cfg = compose_notebook_config(
        root / "participants/nikita/notebooks/configs",
        "model_deeplob",
        project_root=tmp_path,
        overrides=[f"models/deeplob@model={version}"],
    )
    cfg.data.train = cfg.data.valid = path.name
    cfg.data.max_sequences = 1
    cfg.model.conv_channels = cfg.model.instrument_channels = cfg.model.auxiliary_channels = 2
    cfg.model.inception_channels = cfg.model.hidden_size = 2
    cfg.training.epochs = 1
    cfg.training.chunk_length = 2000
    cfg.training.validation_every_batches = 0
    cfg.outputs.artifact, cfg.outputs.checkpoints, cfg.outputs.report = (
        "artifact",
        "checkpoints",
        "report.json",
    )

    # Act
    artifact = train_from_config(cfg)
    report = evaluate_from_config(cfg, validation_only=True)
    from hft.submission.builder import build_submission

    submission = build_submission(artifact, tmp_path / "deeplob.zip", project_root=tmp_path)

    # Assert
    assert load_model(artifact).feature_columns == tuple(FEATURE_COLUMNS)
    assert -1 <= report["weighted_pearson"] <= 1
    assert submission["isolated_check"]


def test_workflow_derives_input_width(write_sequences, tmp_path):
    # Arrange
    from hft.configuration import compose_notebook_config
    from hft.models import load_model
    from hft.scripts.workflows import train_from_config
    from hft.utils import FEATURE_COLUMNS

    root = Path(__file__).resolve().parents[1]
    data = write_sequences(ids=(11,))
    cfg = compose_notebook_config(root / "src/hft/configs", "workflow", project_root=tmp_path)
    cfg.data.train, cfg.data.valid = data.name, None
    cfg.data.feature_columns = FEATURE_COLUMNS[:7]
    cfg.model.input_size = None
    cfg.model.hidden_size, cfg.model.num_layers = 2, 1
    cfg.training.chunk_length = 10000
    cfg.outputs.artifact = "custom_width"

    # Act
    path = train_from_config(cfg)

    # Assert
    model = load_model(path)
    assert model.input_size == 7
    assert model.feature_columns == tuple(FEATURE_COLUMNS[:7])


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
        "outputs.artifact=artifact",
        "hydra.run.dir=hydra",
    ]
    root = Path(__file__).resolve().parents[1]
    for task, extra in [
        ("train", ["data.valid=null"]),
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
    assert (artifact / "metadata.yaml").exists()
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


def test_workflow_checkpoint_has_full_config_before_fit_finishes(
    write_sequences, tmp_path, monkeypatch
):
    # Arrange
    from hft.configuration import compose_notebook_config
    from hft.models import gru
    from hft.scripts import workflows

    root = Path(__file__).resolve().parents[1]
    train = write_sequences("train.parquet", ids=(11,))
    valid = write_sequences("valid.parquet", ids=(22,))
    cfg = compose_notebook_config(root / "src/hft/configs", "workflow", project_root=tmp_path)
    cfg.data.train, cfg.data.valid = train.name, valid.name
    cfg.model.hidden_size, cfg.model.num_layers = 2, 1
    cfg.training.validation_every_batches = 1
    cfg.training.validation_sample_batches = 1
    cfg.outputs.checkpoints = "monitoring"
    save = gru.GRUModel._save_checkpoint

    def stop_after_checkpoint(self, path, state, **kwargs):
        save(self, path, state, **kwargs)
        raise RuntimeError("stop at baseline")

    monkeypatch.setattr(gru.GRUModel, "_save_checkpoint", stop_after_checkpoint)

    # Act
    with pytest.raises(RuntimeError, match="baseline"):
        workflows.train_from_config(cfg)
    from omegaconf import OmegaConf

    saved = OmegaConf.load(tmp_path / "monitoring/batch-0000000000/metadata.yaml").resolved_config

    # Assert
    assert saved.data.train == "train.parquet"
    assert saved.data.valid == "valid.parquet"
    assert saved.outputs.checkpoints == "monitoring"


@pytest.mark.parametrize("target", ["hft.models.TestLSTMModel.load", "hft.models.load_model"])
def test_workflow_loads_registered_non_gru_model(write_sequences, tmp_path, monkeypatch, target):
    # Arrange
    from test_checkpoints import read_metadata
    from test_training_monitoring import lstm_model_type

    import hft.models
    from hft.configuration import compose_notebook_config
    from hft.scripts.workflows import train_from_config

    model_type = lstm_model_type()
    monkeypatch.setattr(hft.models, "TestLSTMModel", model_type, raising=False)
    model = model_type()
    model.fitted = True
    model.save(tmp_path / "source")
    train = write_sequences(ids=(11,))
    root = Path(__file__).resolve().parents[1]
    cfg = compose_notebook_config(root / "src/hft/configs", "workflow", project_root=tmp_path)
    cfg.model = dict(_target_=target, path="source")
    cfg.data.train, cfg.data.valid = train.name, None
    cfg.training.chunk_length = 10000
    cfg.outputs.artifact = "final"
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)

    # Act
    artifact = train_from_config(cfg)

    # Assert
    assert artifact == tmp_path / "final"
    assert read_metadata(artifact)["kind"] == "test_lstm"
