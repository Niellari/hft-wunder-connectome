import dataclasses
import json

import numpy as np
import pytest
import test_checkpoint_state as state_tests
import torch
from omegaconf import OmegaConf

from hft.data import datasets
from hft.models import artifacts, gru, progress, training
from hft.utils import FEATURE_COLUMNS, TARGET_COLUMNS


def read_metadata(path):
    return OmegaConf.to_container(OmegaConf.load(path / "metadata.yaml"), resolve=True)


def write_legacy_artifact(model, path, *, state=None, best=None):
    """Writes the original v1 layout without using the evolving artifact writer."""
    path.mkdir()
    manifest = dict(
        format_version=1,
        kind="gru",
        architecture=model.architecture,
        feature_columns=FEATURE_COLUMNS,
        target_columns=list(TARGET_COLUMNS),
        weights="model.pt",
        selected_epoch=None if state else model.selected_epoch,
        history=state.history if state else [dataclasses.asdict(r) for r in model.history],
    )
    if state is not None:
        manifest["training_state"] = "training_state.json"
        (path / "training_state.json").write_text(json.dumps(state.to_dict()), encoding="utf-8")
    if best is not None:
        torch.save(best, path / "best_model.pt")
    torch.save(model.network.state_dict(), path / "model.pt")
    (path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    OmegaConf.save(OmegaConf.create(model.resolved_config), path / "resolved_config.yaml")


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
        artifacts.save_gru(model, target, training_state=state)
    assert not target.exists()
    assert (previous / "weights.pt").read_bytes() == before


@pytest.mark.parametrize("fault", ["version", "missing_best", "wrong_best"])
def test_checkpoint_rejects_malformed_state(write_sequences, tmp_path, fault):
    # Arrange
    data, model, state = checkpoint_parts(write_sequences)
    state = completed_state(data, state)
    path = tmp_path / "checkpoint"
    artifacts.save_gru(model, path, training_state=state, best_weights=model.network.state_dict())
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


def test_legacy_artifact_has_no_resume_position(write_sequences, tmp_path):
    # Arrange
    _, model, _ = checkpoint_parts(write_sequences)
    path = tmp_path / "inference"
    write_legacy_artifact(model, path)

    # Act
    loaded = gru.GRUModel.load(path)

    # Assert
    assert getattr(loaded, "_resume_state", None) is None
    assert not (path / "training_state.json").exists()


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


@pytest.mark.parametrize("finished_epoch", [False, True])
def test_legacy_v1_checkpoint_can_resume(write_sequences, tmp_path, finished_epoch):
    # Arrange
    data, model, state = checkpoint_parts(write_sequences)
    state = dataclasses.replace(state, validation_source=data.describe())
    best = None
    if finished_epoch:
        state = completed_state(data, state)
        best = {name: value.clone() for name, value in model.network.state_dict().items()}
    path = tmp_path / "legacy"
    write_legacy_artifact(model, path, state=state, best=best)
    loaded = gru.GRUModel.load(path)
    config = dataclasses.replace(
        training.TrainingConfig.from_config(state.training_config), epochs=2
    )

    # Act
    loaded.fit(data, val_data=data, training=config, checkpoint_dir=tmp_path / "continued")
    final = gru.GRUModel.load(tmp_path / "continued/batch-0000000002")

    # Assert
    assert final._resume_state.train_batches_seen == 2
    assert final._resume_state.optimizer_steps == 4
    assert len(loaded.history) == 2
    assert (path / "manifest.json").exists()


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


def test_legacy_v1_partial_epoch_statistics_continue(write_sequences, tmp_path):
    # Arrange
    data = datasets.SequenceDataset(write_sequences(ids=(11, 22)))
    model = gru.GRUModel(hidden_size=2, num_layers=1)
    model.fitted = True
    state = state_tests.make_state(data)
    config = training.TrainingConfig.from_config(state.training_config)
    model.resolved_config["training"] = state.training_config
    tracker = progress.TrainingProgress(config, emit=False)
    tracker.start_epoch(1)
    tracker.add_step(0.1, 19802, 0.5)
    tracker.add_step(0.1, 20000, 0.5)
    first = next(iter(data))
    tracker.add_sequence(first, first.targets)
    state = dataclasses.replace(
        state,
        next_batch_index=1,
        next_seq_ix=22,
        train_batches_seen=1,
        optimizer_steps=2,
        progress_state=tracker.to_state(),
        validation_source=data.describe(),
    )
    path = tmp_path / "legacy"
    write_legacy_artifact(model, path, state=state)

    # Act
    loaded = gru.GRUModel.load(path).fit(
        data, val_data=data, training=config, checkpoint_dir=tmp_path / "continued"
    )
    final = read_metadata(tmp_path / "continued/batch-0000000002")["training_state"]

    # Assert
    assert final["optimizer_steps"] == 4
    assert final["progress_state"]["total"]["elements"] == 79604
    assert final["progress_state"]["total"]["metric"]["blocks_seen"] == 2
    assert len(loaded.history) == 1


def test_legacy_v1_keeps_strict_recurrent_update_validation(write_sequences, tmp_path):
    # Arrange
    data, model, state = checkpoint_parts(write_sequences)
    state = completed_state(data, state)
    path = tmp_path / "legacy"
    write_legacy_artifact(model, path, state=state, best=model.network.state_dict())
    payload = state.to_dict()
    payload["optimizer_steps"] = 1
    payload["history"][0]["optimizer_steps"] = 1
    payload["progress_state"]["total"]["updates"] = 1
    (path / "training_state.json").write_text(json.dumps(payload), encoding="utf-8")

    # Act / Assert
    with pytest.raises(ValueError, match="legacy recurrent"):
        gru.GRUModel.load(path)
