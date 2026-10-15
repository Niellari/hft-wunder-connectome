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
