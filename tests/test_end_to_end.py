from pathlib import Path

from hydra.utils import instantiate

from hft.configuration import compose_notebook_config


def test_participant_composition_and_model_selection(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.chdir(tmp_path)
    config_dir = root / "participants/nikita/notebooks/configs"
    for version, size in [("v1", 128), ("v2", 64)]:
        cfg = compose_notebook_config(
            config_dir, "model", project_root=root, overrides=[f"models/gru@model={version}"]
        )
        model = instantiate(cfg.model)
        assert model.architecture["hidden_size"] == size
        assert model.architecture["input_size"] == 112
        assert cfg.training.seed == 42


def test_documented_notebook_example_runs(write_sequences, tmp_path, monkeypatch):
    # Arrange
    root = Path(__file__).resolve().parents[1]
    text = (root / "docs/model_workflows.md").read_text(encoding="utf-8")
    example = text.split("## Пример ноутбука", 1)[1].split("```python", 1)[1].split("```", 1)[0]
    train = write_sequences("train.parquet", ids=(11,))
    valid = write_sequences("valid.parquet", ids=(22,))
    compose = compose_notebook_config

    def small_configuration(*args, overrides, **kwargs):
        cfg = compose(*args, overrides=overrides, **kwargs)
        cfg.data.train, cfg.data.valid = str(train), str(valid)
        cfg.model.hidden_size, cfg.model.num_layers = 2, 1
        cfg.training.epochs, cfg.training.chunk_length = 1, 10000
        cfg.outputs.artifact = str(tmp_path / "artifact")
        return cfg

    monkeypatch.setattr("hft.configuration.compose_notebook_config", small_configuration)
    monkeypatch.chdir(root)
    namespace = {}

    # Act
    exec(compile(example, str(root / "docs/model_workflows.md"), "exec"), namespace)

    # Assert
    assert namespace["report"]["selected_rows"] == 6634
    assert namespace["predictions"].shape == (20000, 2)


def test_train_validate_build_submission_roundtrip(write_sequences, tmp_path):
    from hft.scripts.workflows import evaluate_from_config, train_from_config
    from hft.submission.builder import build_submission_from_config

    train = write_sequences("train.parquet", ids=(11,), scored=False)
    valid = write_sequences("valid.parquet", ids=(22,))
    root = Path(__file__).resolve().parents[1]
    cfg = compose_notebook_config(root / "src/hft/configs", "workflow", project_root=tmp_path)
    cfg.data.train, cfg.data.valid = train.name, valid.name
    cfg.data.max_sequences = 1
    cfg.data.valid = None
    cfg.model.hidden_size, cfg.model.num_layers = 2, 1
    cfg.training.chunk_length = 1000
    artifact = train_from_config(cfg)
    assert artifact.exists()
    cfg.data.valid = valid.name
    report = evaluate_from_config(cfg, validation_only=True)
    assert report["selected_rows"] == 6634
    deployment = build_submission_from_config(cfg)
    assert deployment["isolated_check"] is True


def test_checkpoint_resume_validate_and_submission(write_sequences, tmp_path, monkeypatch):
    # Arrange
    import dataclasses

    import numpy as np
    import test_training_resume as resume_tests
    from omegaconf import OmegaConf
    from test_checkpoints import read_metadata

    from hft.models import gru
    from hft.scripts import workflows
    from hft.submission import builder

    train, valid, training, checkpoint = resume_tests.interrupted_run(
        write_sequences, tmp_path, monkeypatch
    )
    saved_state = read_metadata(checkpoint)["training_state"]
    root = Path(__file__).resolve().parents[1]
    cfg = compose_notebook_config(root / "src/hft/configs", "workflow", project_root=tmp_path)
    cfg.data.train, cfg.data.valid = train.path.name, valid.path.name
    cfg.training = OmegaConf.create(dataclasses.asdict(training))
    cfg.model = {
        "_target_": "hft.models.gru.GRUModel.load",
        "path": checkpoint.relative_to(tmp_path).as_posix(),
    }
    cfg.outputs.checkpoints = "continued"
    cfg.outputs.artifact = "final"
    cfg.outputs.report = "validation.json"
    cfg.outputs.submission = "submission.zip"
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)

    # Act
    artifact = workflows.train_from_config(cfg)
    report = workflows.evaluate_from_config(cfg, validation_only=True)
    loaded = gru.GRUModel.load(artifact)
    last = gru.GRUModel.load(tmp_path / "continued/batch-0000000003")
    final_predictions = next(loaded.predict(valid)).predictions
    checkpoint_predictions = next(last.predict(valid)).predictions
    deployment = builder.build_submission_from_config(cfg)

    # Assert
    assert artifact == tmp_path / "final"
    assert last._resume_state.train_batches_seen == 3
    assert last._resume_state.next_batch_index == 0
    assert last._resume_state.validation_seq_ids == saved_state["validation_seq_ids"]
    assert [r["train_batches_seen"] for r in last._resume_state.validation_history] == [0, 1, 2, 3]
    assert report["selected_rows"] == 6634
    assert loaded.selected_epoch == 1
    np.testing.assert_array_equal(final_predictions, checkpoint_predictions)
    assert deployment["isolated_check"] is True
