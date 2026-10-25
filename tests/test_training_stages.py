from dataclasses import replace

import torch

from hft.data import SequenceDataset
from hft.models import GRUModel, TrainingConfig, load_model
from hft.models import training as training_module


def test_finetune_preserves_loaded_weights_at_first_forward(write_sequences, tmp_path):
    # Arrange
    data = SequenceDataset(write_sequences(ids=(11,)))
    model = GRUModel(hidden_size=2, num_layers=1)
    config = TrainingConfig(chunk_length=10000, log_every_sequences=0)
    model.fit(data, training=config)
    model.save(tmp_path / "parent")
    loaded = load_model(tmp_path / "parent")
    before = {name: value.clone() for name, value in loaded.network.state_dict().items()}
    observed = []

    def observe(module, args):
        if not observed:
            observed.append({name: value.clone() for name, value in module.state_dict().items()})

    loaded.network.register_forward_pre_hook(observe)

    # Act
    loaded.fit(
        data, training=replace(config, mode="finetune", learning_rate=1e-4, chunk_length=20000)
    )

    # Assert
    for name, value in before.items():
        torch.testing.assert_close(observed[0][name], value, rtol=0, atol=0)
    assert len(loaded.history) == 2
    assert loaded.history[0].stage_id != loaded.history[1].stage_id
    assert loaded.train_history


def test_checkpoint_without_validation_restores_optimizer(write_sequences, tmp_path):
    # Arrange
    data = SequenceDataset(write_sequences(ids=(11, 22)))
    config = TrainingConfig(chunk_length=20000, checkpoint_every_batches=1, log_every_sequences=0)
    model = GRUModel(hidden_size=2, num_layers=1)

    # Act
    model.fit(data, training=config, checkpoint_dir=tmp_path / "checkpoints")
    loaded = load_model(tmp_path / "checkpoints/batch-0000000001")

    # Assert
    assert loaded._resume_payload["optimizer"]["state"]
    assert loaded._resume_state.next_batch_index == 1
    assert loaded._resume_state.format_version == 3


def test_resume_restores_optimizer_scheduler_rng_and_weights(write_sequences, tmp_path):
    # Arrange
    data = SequenceDataset(write_sequences(ids=(11, 22, 33)))
    config = TrainingConfig(
        epochs=2,
        chunk_length=10000,
        checkpoint_every_batches=1,
        log_every_sequences=0,
        scheduler={"kind": "cosine", "decay_updates": 20},
    )
    original = GRUModel(hidden_size=2, num_layers=2, dropout=0.2)
    original.fit(data, training=config, checkpoint_dir=tmp_path / "original")
    resumed = load_model(tmp_path / "original/batch-0000000002")
    torch.manual_seed(99999)

    # Act
    resumed.fit(data, training=replace(config, mode="resume"), checkpoint_dir=tmp_path / "resumed")
    before = load_model(tmp_path / "original/batch-0000000006")
    after = load_model(tmp_path / "resumed/batch-0000000006")

    # Assert
    for name, tensor in before.network.state_dict().items():
        torch.testing.assert_close(after.network.state_dict()[name], tensor, rtol=0, atol=0)
    assert after._resume_state.scheduler_updates == before._resume_state.scheduler_updates
    assert after._resume_payload["optimizer"]["schedule_updates"] == 12
    for key, values in before._resume_payload["optimizer"]["state"].items():
        for name, tensor in values.items():
            torch.testing.assert_close(
                after._resume_payload["optimizer"]["state"][key][name], tensor, rtol=0, atol=0
            )


def test_resume_with_reset_optimizer_still_restores_rng(write_sequences, tmp_path):
    # Arrange
    data = SequenceDataset(write_sequences(ids=(11, 22)))
    config = TrainingConfig(chunk_length=20000, checkpoint_every_batches=1, log_every_sequences=0)
    model = GRUModel(hidden_size=2, num_layers=1)
    model.fit(data, training=config, checkpoint_dir=tmp_path / "original")
    resumed = load_model(tmp_path / "original/batch-0000000001")
    expected_rng = resumed._resume_payload["rng"]["torch"].clone()
    observed = []
    resumed.network.register_forward_pre_hook(
        lambda module, args: observed.append(torch.get_rng_state())
    )
    torch.manual_seed(888)

    # Act
    resumed.fit(
        data,
        training=replace(config, optimizer_policy="reset"),
        checkpoint_dir=tmp_path / "resumed",
    )

    # Assert
    torch.testing.assert_close(observed[0], expected_rng, rtol=0, atol=0)


def test_seconds_checkpoint_and_history_without_validation(write_sequences, tmp_path, monkeypatch):
    # Arrange
    data = SequenceDataset(write_sequences(ids=(11, 22, 33)))
    config = TrainingConfig(
        chunk_length=20000,
        checkpoint_every_batches=0,
        checkpoint_every_seconds=1,
        train_history_every_batches=1,
        log_every_sequences=0,
    )
    values = iter(range(10000))
    monkeypatch.setattr(training_module, "perf_counter", lambda: float(next(values)))
    model = GRUModel(hidden_size=2, num_layers=1)

    # Act
    model.fit(data, training=config, checkpoint_dir=tmp_path / "checkpoints")
    loaded = load_model(tmp_path / "checkpoints/batch-0000000001")

    # Assert
    assert [record["train_batches_seen"] for record in model.train_history] == [1, 2, 3]
    assert loaded.train_history[0]["train_batches_seen"] == 1
    assert loaded._resume_state.next_batch_index == 1


def test_finetune_mid_first_epoch_uses_new_stage_id(write_sequences, tmp_path):
    # Arrange
    data = SequenceDataset(write_sequences(ids=(11, 22)))
    config = TrainingConfig(
        chunk_length=20000,
        log_every_sequences=0,
        validation_every_batches=1,
        validation_sample_batches=1,
    )
    GRUModel(hidden_size=1, num_layers=1).fit(
        data, val_data=data, training=config, checkpoint_dir=tmp_path / "original"
    )
    loaded = load_model(tmp_path / "original/batch-0000000001")
    previous = loaded.stage_id

    # Act
    loaded.fit(
        data,
        val_data=data,
        training=replace(config, mode="finetune"),
        checkpoint_dir=tmp_path / "finetune",
    )

    # Assert
    assert previous != loaded.stage_id
    assert loaded.validation_history[0]["stage_id"] == previous
