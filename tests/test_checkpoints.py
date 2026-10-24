import dataclasses

import numpy as np
import pytest
import test_checkpoint_state as state_tests
import torch
from omegaconf import OmegaConf

from hft.data import datasets
from hft.models import artifacts, gru, progress, training


def read_metadata(path):
    return OmegaConf.to_container(OmegaConf.load(path / "metadata.yaml"), resolve=True)


def checkpoint_parts(write_sequences):
    data = datasets.SequenceDataset(write_sequences(ids=(11,)))
    model = gru.GRUModel(hidden_size=2, num_layers=1)
    model.fitted = True
    state = state_tests.make_state(data)
    model.resolved_config["training"] = state.training_config
    return data, model, state


def completed_state(data, state):
    tracker = progress.TrainingProgress(
        training.TrainingConfig.from_config(state.training_config), emit=False
    )
    tracker.start_epoch(1)
    batch = next(iter(data))
    tracker.add_step(0.1, 19802, 0.5)
    tracker.add_step(0.1, 20000, 0.5)
    tracker.add_sequence(batch, batch.targets)
    tracker.finish_interval()
    return dataclasses.replace(
        state,
        next_epoch=2,
        next_batch_index=0,
        next_seq_ix=None,
        train_batches_seen=1,
        optimizer_steps=2,
        progress_state=tracker.to_state(),
        validation_source=data.describe(),
        best_epoch=1,
        best_score=0.3,
        history=[
            dict(epoch=1, training_mse=0.1, validation={"weighted_pearson": 0.3}, optimizer_steps=2)
        ],
    )


@pytest.fixture
def checkpoint_with_validation_history(write_sequences, tmp_path):
    data, model, state = checkpoint_parts(write_sequences)
    report = dict(
        scope="mini",
        train_batches_seen=0,
        validation_seq_ids=[11],
        t0=0.2,
        t1=0.4,
        weighted_pearson=0.3,
    )
    state = dataclasses.replace(
        state,
        training_config={
            **state.training_config,
            "validation_every_batches": 1,
            "validation_sample_batches": 1,
        },
        validation_source=data.describe(),
        validation_seq_ids=[11],
        validation_history=[report],
    )
    path = tmp_path / "checkpoint"
    artifacts.save_model(model, path, training_state=state, validation_report=report)
    return path, [report]


@pytest.mark.parametrize(
    "load", [artifacts.load_model, gru.GRUModel.load], ids=["load_model", "GRUModel.load"]
)
def test_checkpoint_load_restores_validation_history(checkpoint_with_validation_history, load):
    # Arrange
    path, expected_history = checkpoint_with_validation_history

    # Act
    model = load(path)

    # Assert
    assert model.validation_history == expected_history


def test_loaded_validation_history_does_not_mutate_resume_state(checkpoint_with_validation_history):
    # Arrange
    path, expected_history = checkpoint_with_validation_history
    model = artifacts.load_model(path)

    # Act
    model.validation_history[0]["t0"] = -0.5
    model.validation_history[0]["validation_seq_ids"].append(22)
    model.validation_history.clear()

    # Assert
    assert model._resume_state.validation_history == expected_history


def test_checkpoint_is_inference_artifact(write_sequences, tmp_path):
    # Arrange
    data, model, state = checkpoint_parts(write_sequences)
    path = tmp_path / "checkpoint"
    model.selected_epoch = 7
    x = next(iter(data)).features[0]
    expected = model.create_predictor().predict_step(x)

    # Act
    artifacts.save_model(model, path, training_state=state, validation_report={"scope": "mini"})
    loaded = gru.GRUModel.load(path)
    prediction = loaded.create_predictor().predict_step(x)
    metadata = read_metadata(path)["training_state"]

    # Assert
    np.testing.assert_array_equal(prediction, expected)
    assert loaded.selected_epoch is None
    assert model.selected_epoch == 7
    assert loaded._resume_state == state
    assert metadata["continuation_mode"] == "fresh_optimizer"
    assert not {"optimizer", "rng", "gradients"}.intersection(metadata)
    assert read_metadata(path)["validation"]["scope"] == "mini"
    assert all(v.device.type == "cpu" for v in loaded.network.state_dict().values())


def test_checkpoint_preserves_position_and_best_weights(write_sequences, tmp_path):
    # Arrange
    data, model, state = checkpoint_parts(write_sequences)
    state = completed_state(data, state)
    best = {key: value.detach().cpu() + 1 for key, value in model.network.state_dict().items()}
    path = tmp_path / "checkpoint"

    # Act
    artifacts.save_model(
        model,
        path,
        training_state=state,
        best_weights=best,
        validation_report={"scope": "mini"},
        full_validation_report={"scope": "full"},
    )
    loaded = gru.GRUModel.load(path)

    # Assert
    assert loaded._resume_state.next_epoch == 2
    assert loaded._resume_state.train_batches_seen == 1
    for name, weights in best.items():
        torch.testing.assert_close(loaded._resume_best_weights[name], weights)
    assert read_metadata(path)["validation"]["scope"] == "mini"
    assert read_metadata(path)["full_validation"]["scope"] == "full"


def test_checkpoint_publish_is_atomic(write_sequences, tmp_path, monkeypatch):
    # Arrange
    _, model, state = checkpoint_parts(write_sequences)
    previous = tmp_path / "previous"
    model.save(previous)
    before = (previous / "weights.pt").read_bytes()
    target = tmp_path / "new"
    save = torch.save

    def interrupted_save(*args, **kwargs):
        save(*args, **kwargs)
        raise OSError("simulated interrupted write")

    monkeypatch.setattr(torch, "save", interrupted_save)

    # Act / Assert
    with pytest.raises(OSError, match="interrupted"):
        artifacts.save_model(model, target, training_state=state)
    assert not target.exists()
    assert (previous / "weights.pt").read_bytes() == before


@pytest.mark.parametrize("fault", ["version", "missing_best", "wrong_best"])
def test_checkpoint_rejects_malformed_state(write_sequences, tmp_path, fault):
    # Arrange
    data, model, state = checkpoint_parts(write_sequences)
    state = completed_state(data, state)
    path = tmp_path / "checkpoint"
    artifacts.save_model(model, path, training_state=state, best_weights=model.network.state_dict())
    if fault == "version":
        metadata = read_metadata(path)
        metadata["training_state"]["format_version"] = 99
        OmegaConf.save(OmegaConf.create(metadata), path / "metadata.yaml")
    else:
        weights = torch.load(path / "weights.pt", weights_only=True)
        if fault == "missing_best":
            del weights["best"]
        else:
            weights["best"] = {"wrong": torch.zeros(1)}
        torch.save(weights, path / "weights.pt")

    # Act / Assert
    with pytest.raises(ValueError):
        gru.GRUModel.load(path)


def test_checkpoint_has_two_files(write_sequences, tmp_path):
    # Arrange
    _, model, state = checkpoint_parts(write_sequences)
    path = tmp_path / "checkpoint"

    # Act
    model._save_checkpoint(path, state, validation_report={"scope": "mini"})

    # Assert
    assert {p.name for p in path.iterdir()} == {"weights.pt", "metadata.yaml"}
    metadata = OmegaConf.to_container(OmegaConf.load(path / "metadata.yaml"), resolve=True)
    assert metadata["training_state"] == state.to_dict()
    assert metadata["validation"]["scope"] == "mini"


def test_non_gru_artifact_roundtrip(tmp_path):
    # Arrange
    from test_training_monitoring import lstm_model_type

    model = lstm_model_type()()
    model.fitted = True
    x = np.zeros(112, np.float32)
    expected = model.create_predictor().predict_step(x)
    path = tmp_path / "lstm"

    # Act
    model.save(path)
    loaded = artifacts.load_model(path)
    prediction = loaded.create_predictor().predict_step(x)

    # Assert
    assert type(loaded) is type(model)
    assert {p.name for p in path.iterdir()} == {"weights.pt", "metadata.yaml"}
    np.testing.assert_array_equal(prediction, expected)


def test_typed_loader_rejects_other_model_kind(tmp_path):
    # Arrange
    from test_training_monitoring import lstm_model_type

    model = lstm_model_type()()
    model.fitted = True
    path = tmp_path / "lstm"
    model.save(path)

    # Act / Assert
    with pytest.raises(ValueError, match="kind"):
        gru.GRUModel.load(path)


def test_two_file_checkpoint_keeps_current_and_best(write_sequences, tmp_path):
    # Arrange
    data, model, state = checkpoint_parts(write_sequences)
    state = completed_state(data, state)
    current = {name: value.clone() for name, value in model.network.state_dict().items()}
    best = {name: value + 1 for name, value in current.items()}
    path = tmp_path / "checkpoint"

    # Act
    model._save_checkpoint(path, state, best_weights=best)
    loaded = gru.GRUModel.load(path)
    weights = torch.load(path / "weights.pt", weights_only=True)

    # Assert
    assert {p.name for p in path.iterdir()} == {"weights.pt", "metadata.yaml"}
    assert set(weights) == {"current", "best"}
    for name, value in current.items():
        torch.testing.assert_close(loaded.network.state_dict()[name], value)
        torch.testing.assert_close(loaded._resume_best_weights[name], best[name])


@pytest.mark.parametrize("fault", ["score", "missing", "epoch"])
def test_state_rejects_best_state_inconsistent_with_history(write_sequences, fault):
    # Arrange
    data, _, state = checkpoint_parts(write_sequences)
    payload = completed_state(data, state).to_dict()
    if fault == "score":
        payload["best_score"] = 0.9
    elif fault == "missing":
        payload["best_epoch"] = payload["best_score"] = None
    else:
        payload["training_config"]["epochs"] = 2
        payload["next_epoch"] = 3
        payload["train_batches_seen"] = 2
        payload["optimizer_steps"] = 4
        payload["progress_state"]["epoch"] = 2
        payload["history"].append(
            dict(epoch=2, training_mse=0.1, validation={"weighted_pearson": 0.2}, optimizer_steps=4)
        )
        payload["best_epoch"], payload["best_score"] = 2, 0.2

    # Act / Assert
    with pytest.raises(ValueError, match="best"):
        training.TrainingState.from_dict(payload)
