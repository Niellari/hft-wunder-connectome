from dataclasses import asdict
from pathlib import Path

import pytest

from hft.configuration import compose_notebook_config
from hft.models import TrainingConfig
from hft.models import training as training_module


@pytest.mark.parametrize("preset", ["default", "gpu", "ddp"])
def test_presets_use_one_chunk_length_and_thousand_batch_checkpoints(preset):
    # Arrange
    root = Path(__file__).resolve().parents[1]

    # Act
    cfg = compose_notebook_config(
        root / "src/hft/configs", "workflow", project_root=root, overrides=[f"training={preset}"]
    )
    training = TrainingConfig.from_config(cfg.training)

    # Assert
    assert training.chunk_length == 100
    assert training.checkpoint_every_batches == 1000
    assert cfg.evaluation.chunk_length == 100
    for name in (
        "checkpoint_every_seconds",
        "validation_device",
        "validation_batch_size",
        "validation_chunk_length",
        "optimizer_policy",
        "distributed_timeout_seconds",
        "tuning",
        "profiling",
        "stability",
    ):
        assert name not in cfg.training


def test_previous_checkpoint_configuration_normalizes_removed_options():
    # Arrange
    archived = asdict(TrainingConfig())
    archived.update(
        checkpoint_every_seconds=300,
        validation_device="cpu",
        validation_batch_size=2,
        validation_chunk_length=512,
    )
    archived["tuning"].update(chunk_lengths=[64, 128], apply_chunk_length=True)

    # Act
    normalized = TrainingConfig.from_config(archived)

    # Assert
    assert not hasattr(normalized, "checkpoint_every_seconds")
    assert not hasattr(normalized, "validation_device")
    assert not hasattr(normalized, "validation_batch_size")
    assert not hasattr(normalized, "validation_chunk_length")
    assert "chunk_lengths" not in normalized.tuning
    assert "apply_chunk_length" not in normalized.tuning
    assert archived["tuning"]["apply_chunk_length"] is True


def test_tuning_only_changes_batch_size(monkeypatch):
    # Arrange
    observed = []
    config = TrainingConfig(chunk_length=100, tuning={"enabled": True, "batch_sizes": [1]})

    def measure(model, batches, candidate, options, **kwargs):
        observed.append(candidate.chunk_length)
        return dict(
            status="ok",
            batch_size=candidate.batch_size,
            chunk_length=candidate.chunk_length,
            rows_per_second=1.0,
            memory_headroom_fraction=None,
        )

    monkeypatch.setattr(training_module, "_measure_training_candidate", measure)

    # Act
    effective, report = training_module.tune_training(object(), [object()], config)

    # Assert
    assert observed == [100]
    assert effective.chunk_length == 100
    assert len(report["candidates"]) == 1


def test_validation_uses_training_device_batch_size_and_chunk_length():
    # Arrange
    from test_device_evaluation import CumulativeModel, make_batch

    from hft.evaluation.evaluator import evaluate_validation

    model = CumulativeModel()
    config = TrainingConfig(device="cpu", batch_size=3, chunk_length=100)

    # Act
    report = evaluate_validation(
        model,
        [make_batch(1), make_batch(2)],
        epoch=1,
        train_batches_seen=0,
        artifact=None,
        scope="mini",
        training=config,
    )

    # Assert
    assert report["device"] == config.device
    assert report["batch_size"] == config.batch_size
    assert report["chunk_length"] == config.chunk_length


def test_advanced_preset_matches_runtime_defaults():
    # Arrange
    root = Path(__file__).resolve().parents[1]

    # Act
    cfg = compose_notebook_config(
        root / "src/hft/configs", "workflow", project_root=root, overrides=["training=advanced"]
    )
    training = TrainingConfig.from_config(cfg.training)

    # Assert
    assert asdict(training) == asdict(TrainingConfig())


def test_tuning_respects_configured_memory_reserve(monkeypatch):
    # Arrange
    config = TrainingConfig(tuning={"enabled": True, "batch_sizes": [1], "memory_fraction": 0.7})

    def measure(model, batches, candidate, options, **kwargs):
        return dict(
            status="ok",
            batch_size=1,
            chunk_length=100,
            rows_per_second=1.0,
            memory_headroom_fraction=0.2,
        )

    monkeypatch.setattr(training_module, "_measure_training_candidate", measure)

    # Act / Assert
    with pytest.raises(ValueError, match="no safe training tuning candidate"):
        training_module.tune_training(object(), [object()], config)


def test_fit_validation_follows_runtime_device_mapping(write_sequences, monkeypatch):
    # Arrange
    from hft.data import SequenceDataset
    from hft.models import GRUModel
    from hft.utils import FEATURE_COLUMNS

    data = SequenceDataset(write_sequences(ids=(11,)), feature_columns=FEATURE_COLUMNS[:2])
    runtime = training_module.DistributedRuntime(device="cpu")
    monkeypatch.setattr(training_module.DistributedRuntime, "from_config", lambda config: runtime)
    config = TrainingConfig(device="cuda:1", chunk_length=20000, log_every_sequences=0)
    model = GRUModel(hidden_size=1, num_layers=1, input_size=2)

    # Act
    model.fit(data, val_data=data, training=config)

    # Assert
    assert model.history[-1].validation["device"] == "cpu"
