import dataclasses
import json

import numpy as np
import pytest
import test_checkpoint_state as state_tests
import torch

from hft.data import datasets
from hft.models import artifacts, gru, progress, training


def checkpoint_parts(write_sequences):
    data = datasets.SequenceDataset(write_sequences(ids=(11,)))
    model = gru.GRUModel(hidden_size=2, num_layers=1)
    model.fitted = True
    state = state_tests.make_state(data)
    model.resolved_config["training"] = state.training_config
    return data, model, state


def completed_state(data, state):
    tracker = progress._TrainingProgress(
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
        history=[dict(epoch=1, training_mse=0.1, validation={"weighted_pearson": 0.3})],
    )


def test_checkpoint_is_inference_artifact(write_sequences, tmp_path):
    # Arrange
    data, model, state = checkpoint_parts(write_sequences)
    path = tmp_path / "checkpoint"
    model.selected_epoch = 7
    x = next(iter(data)).features[0]
    expected = model.create_predictor().predict_step(x)

    # Act
    artifacts.save_gru(model, path, training_state=state, validation_report={"scope": "mini"})
    loaded = gru.GRUModel.load(path)
    prediction = loaded.create_predictor().predict_step(x)
    metadata = json.loads((path / "training_state.json").read_text())

    # Assert
    np.testing.assert_array_equal(prediction, expected)
    assert loaded.selected_epoch is None
    assert model.selected_epoch == 7
    assert loaded._resume_state == state
    assert metadata["continuation_mode"] == "fresh_optimizer"
    assert not {"optimizer", "rng", "gradients"}.intersection(metadata)
    assert json.loads((path / "validation.json").read_text())["scope"] == "mini"
    assert all(v.device.type == "cpu" for v in loaded.network.state_dict().values())


def test_checkpoint_preserves_position_and_best_weights(write_sequences, tmp_path):
    # Arrange
    data, model, state = checkpoint_parts(write_sequences)
    state = completed_state(data, state)
    best = {key: value.detach().cpu() + 1 for key, value in model.network.state_dict().items()}
    path = tmp_path / "checkpoint"

    # Act
    artifacts.save_gru(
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
    assert (path / "validation.json").exists()
    assert (path / "full_validation.json").exists()


def test_checkpoint_publish_is_atomic(write_sequences, tmp_path, monkeypatch):
    # Arrange
    _, model, state = checkpoint_parts(write_sequences)
    previous = tmp_path / "previous"
    model.save(previous)
    before = (previous / "model.pt").read_bytes()
    target = tmp_path / "new"
    save = torch.save

    def interrupted_save(*args, **kwargs):
        save(*args, **kwargs)
        raise OSError("simulated interrupted write")

    monkeypatch.setattr(torch, "save", interrupted_save)

    # Act / Assert
    with pytest.raises(OSError, match="interrupted"):
        artifacts.save_gru(model, target, training_state=state)
    assert not target.exists()
    assert (previous / "model.pt").read_bytes() == before


@pytest.mark.parametrize("fault", ["version", "missing_best", "wrong_best"])
def test_checkpoint_rejects_malformed_state(write_sequences, tmp_path, fault):
    # Arrange
    data, model, state = checkpoint_parts(write_sequences)
    state = completed_state(data, state)
    path = tmp_path / "checkpoint"
    artifacts.save_gru(model, path, training_state=state, best_weights=model.network.state_dict())
    if fault == "version":
        payload = state.to_dict()
        payload["format_version"] = 99
        (path / "training_state.json").write_text(json.dumps(payload))
    elif fault == "missing_best":
        (path / "best_model.pt").unlink()
    else:
        torch.save({"wrong": torch.zeros(1)}, path / "best_model.pt")

    # Act / Assert
    with pytest.raises(ValueError):
        gru.GRUModel.load(path)


def test_legacy_artifact_has_no_resume_position(write_sequences, tmp_path):
    # Arrange
    _, model, _ = checkpoint_parts(write_sequences)
    path = tmp_path / "inference"
    model.save(path)

    # Act
    loaded = gru.GRUModel.load(path)

    # Assert
    assert getattr(loaded, "_resume_state", None) is None
    assert not (path / "training_state.json").exists()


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
            dict(epoch=2, training_mse=0.1, validation={"weighted_pearson": 0.2})
        )
        payload["best_epoch"], payload["best_score"] = 2, 0.2

    # Act / Assert
    with pytest.raises(ValueError, match="best"):
        training.TrainingState.from_dict(payload)
