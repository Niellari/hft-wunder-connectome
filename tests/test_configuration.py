from pathlib import Path

import pytest
from omegaconf import OmegaConf


@pytest.mark.parametrize(
    "preset,batch_size,chunk_length,num_workers",
    [("gpu", 16, 100, 2), ("research_gpu", 4, 256, 0)],
)
def test_gpu_preset_uses_existing_training_contract(preset, batch_size, chunk_length, num_workers):
    # Arrange
    from hft.configuration import compose_notebook_config
    from hft.models import TrainingConfig

    root = Path(__file__).resolve().parents[1]

    # Act
    cfg = compose_notebook_config(
        root / "src/hft/configs",
        "workflow",
        project_root=root,
        overrides=[f"training={preset}"],
    )
    training = TrainingConfig.from_config(cfg.training)

    # Assert
    assert training.device == "cuda"
    assert training.batch_size == batch_size
    assert training.chunk_length == chunk_length
    assert training.loader["num_workers"] == num_workers


@pytest.mark.parametrize(
    "version,late,auxiliary,inception,states",
    [
        ("v2", 2, "cnn", 64, 9),
        ("v3", 1, "mlp", 32, 6),
    ],
)
def test_deeplob_presets_are_configurable(version, late, auxiliary, inception, states):
    # Arrange
    from hydra.utils import instantiate

    from hft.configuration import compose_notebook_config

    root = Path(__file__).resolve().parents[1]

    # Act
    cfg = compose_notebook_config(
        root / "participants/nikita/notebooks/configs",
        "model_deeplob",
        project_root=root,
        overrides=[f"models/deeplob@model={version}"],
    )
    model = instantiate(cfg.model)

    # Assert
    assert cfg.model.early_temporal_layers == 0 and cfg.model.grouped_instruments is True
    assert cfg.model.late_temporal_layers == late and cfg.model.auxiliary_encoder == auxiliary
    assert cfg.model.inception_channels == inception and cfg.model.hidden_size == 64
    assert len(model.network.initial_state(1)) == states


def test_deeplob_configuration_from_another_cwd(tmp_path, monkeypatch):
    # Arrange
    from hydra.utils import instantiate

    from hft.configuration import compose_notebook_config
    from hft.models import DeepLOBModel
    from hft.models.training import TrainingConfig

    root = Path(__file__).resolve().parents[1]
    monkeypatch.chdir(tmp_path)

    # Act
    cfg = compose_notebook_config(
        root / "participants/nikita/notebooks/configs",
        "model_deeplob",
        project_root=root,
        overrides=["model.use_projection=false", "experiment.name=unique"],
    )
    shared = compose_notebook_config(
        root / "src/hft/configs",
        "workflow",
        project_root=root,
        overrides=["~models/gru@model", "+models/deeplob@model=v1"],
    )
    model = instantiate(cfg.model)

    # Assert
    assert isinstance(model, DeepLOBModel)
    assert isinstance(instantiate(shared.model), DeepLOBModel)
    assert cfg.model.input_size == 112 and cfg.model.output_size == 2
    assert (
        cfg.model.conv_channels,
        cfg.model.instrument_channels,
        cfg.model.auxiliary_channels,
        cfg.model.inception_channels,
        cfg.model.hidden_size,
    ) == (16, 32, 16, 64, 64)
    assert cfg.model.use_projection is False
    assert shared.model.use_projection is True
    assert cfg.training.epochs == 5 and cfg.training.chunk_length == 100
    assert shared.training.chunk_length == 100
    assert TrainingConfig().chunk_length == 100
    assert cfg.outputs.artifact.endswith("/unique")
    assert cfg.outputs.checkpoints.endswith("/unique")


def test_yaml_validation_seed_inherits_training_seed():
    # Arrange
    from hft.configuration import compose_notebook_config

    root = Path(__file__).resolve().parents[1]
    cfg = compose_notebook_config(
        root / "src/hft/configs", "workflow", project_root=root, overrides=["training.seed=17"]
    )

    # Act
    seed = OmegaConf.to_container(cfg.training, resolve=True)["validation_sample_seed"]

    # Assert
    assert seed == 17
    cfg.training.validation_sample_seed = 42
    assert cfg.training.validation_sample_seed == 42


def test_repeated_composition_from_another_cwd(tmp_path, monkeypatch):
    from hft.configuration import compose_notebook_config, resolve_path

    root = Path(__file__).resolve().parents[1]
    monkeypatch.chdir(tmp_path)
    for version, size in [("v1", 128), ("v2", 64)]:
        cfg = compose_notebook_config(
            root / "src/hft/configs",
            "workflow",
            project_root=root,
            overrides=[f"models/gru@model={version}"],
        )
        assert cfg.model.hidden_size == size
        assert cfg.model.input_size is None
        assert cfg.model.output_size == 2
        assert resolve_path(Path(cfg.project_root), cfg.data.train) == root / "data/train.parquet"
    existing = OmegaConf.load(root / "participants/nikita/notebooks/configs/analysis_baseline.yaml")
    assert existing.baseline_onnx == "data/baseline.onnx"


@pytest.mark.parametrize(
    "key,value",
    [
        ("epochs", 0),
        ("epochs", True),
        ("chunk_length", 0),
        ("learning_rate", float("nan")),
        ("learning_rate", 0),
        ("weight_decay", -1),
        ("gradient_clip", float("inf")),
        ("seed", True),
    ],
)
def test_training_config_invalid_values(key, value):
    from hft.models.training import TrainingConfig

    with pytest.raises(ValueError):
        TrainingConfig.from_config({key: value})


@pytest.mark.parametrize("preset", ["default", "gru_cpu"])
def test_participant_training_defaults_enable_monitoring(preset):
    # Arrange
    from hft.configuration import compose_notebook_config

    root = Path(__file__).resolve().parents[1]

    # Act
    cfg = compose_notebook_config(
        root / "participants/nikita/notebooks/configs",
        "model",
        project_root=root,
        overrides=[f"training={preset}"],
    )

    # Assert
    assert cfg.training.validation_every_batches == 1000
    assert cfg.training.validation_sample_batches == 50
    assert cfg.training.validation_sample_seed == 42
    assert "checkpoint_every_batches" not in cfg.training
    assert "validation_during_fit" not in cfg.data
    assert "resume_from" not in cfg
