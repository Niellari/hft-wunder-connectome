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


@pytest.mark.skipif(__import__("os").name != "nt", reason="Windows sharing violation")
def test_publish_retries_transient_windows_sharing_violation(
    write_sequences, tmp_path, monkeypatch
):
    # Arrange
    from pathlib import Path

    _, model, state = checkpoint_parts(write_sequences)
    rename = Path.rename
    failed = []

    def sharing_violation(source, target):
        if not failed:
            failed.append(True)
            error = PermissionError("temporary sharing violation")
            error.winerror = 5
            raise error
        return rename(source, target)

    monkeypatch.setattr(Path, "rename", sharing_violation)

    # Act
    artifacts.save_model(model, tmp_path / "retry", training_state=state)

    # Assert
    assert artifacts.load_model(tmp_path / "retry")._resume_state == state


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


def test_loaded_checkpoint_exposes_independent_histories(write_sequences, tmp_path):
    # Arrange
    data, model, state = checkpoint_parts(write_sequences)
    state = completed_state(data, state)
    path = tmp_path / "checkpoint"
    artifacts.save_model(model, path, training_state=state, best_weights=model.network.state_dict())

    # Act
    loaded = artifacts.load_model(path)
    loaded.history[0].validation["weighted_pearson"] = -0.5

    # Assert
    assert loaded._resume_state.history[0]["validation"]["weighted_pearson"] == 0.3
    assert "history" not in read_metadata(path)
    assert "train_history" not in read_metadata(path)
    assert "validation_history" not in read_metadata(path)


def test_loaded_legacy_checkpoint_restores_public_validation_history(write_sequences, tmp_path):
    # Arrange
    data, model, _ = checkpoint_parts(write_sequences)
    config = training.TrainingConfig(
        chunk_length=10000, validation_every_batches=1, validation_sample_batches=1
    )
    report = dict(train_batches_seen=0, validation_seq_ids=[11], weighted_pearson=0.2)
    state = state_tests.make_state(
        data,
        training_config=dataclasses.asdict(config),
        validation_source=data.describe(),
        validation_seq_ids=[11],
        validation_history=[report],
    )
    path = tmp_path / "legacy"
    artifacts.save_model(model, path, training_state=state)
    metadata = read_metadata(path)
    metadata["format_version"] = 3
    metadata["history"] = []
    OmegaConf.save(OmegaConf.create(metadata), path / "metadata.yaml")

    # Act
    loaded = artifacts.load_model(path)
    loaded.validation_history[0]["weighted_pearson"] = -0.5

    # Assert
    assert loaded._resume_state.validation_history == [report]
    assert loaded.validation_history[0]["train_batches_seen"] == 0


def test_checkpoint_roundtrip_restores_optimizer_and_rng(write_sequences, tmp_path):
    # Arrange
    _, model, state = checkpoint_parts(write_sequences)
    optimizer = torch.optim.AdamW(model.network.parameters(), lr=0.003)
    sum(parameter.square().sum() for parameter in model.network.parameters()).backward()
    optimizer.step()
    payload = {"optimizer": optimizer.state_dict(), "rng": {"torch": torch.get_rng_state()}}
    path = tmp_path / "runtime"

    # Act
    artifacts.save_model(model, path, training_state=state, training_payload=payload)
    loaded = artifacts.load_model(path)
    restored = torch.optim.AdamW(loaded.network.parameters())
    restored.load_state_dict(loaded._resume_payload["optimizer"])

    # Assert
    assert read_metadata(path)["format_version"] == 4
    assert restored.param_groups[0]["lr"] == 0.003
    assert len(restored.state) == len(optimizer.state)
    torch.testing.assert_close(loaded._resume_payload["rng"]["torch"], payload["rng"]["torch"])
    for before, after in zip(optimizer.state.values(), restored.state.values(), strict=True):
        torch.testing.assert_close(before["exp_avg"], after["exp_avg"])


def test_checkpoint_uses_live_payload_but_ordinary_save_excludes_it(write_sequences, tmp_path):
    # Arrange
    _, model, state = checkpoint_parts(write_sequences)
    model._training_payload = {"optimizer": {"state": {}, "param_groups": []}, "rng": {}}
    checkpoint, ordinary = tmp_path / "checkpoint", tmp_path / "ordinary"

    # Act
    artifacts.save_model(model, checkpoint, training_state=state)
    artifacts.save_model(model, ordinary)

    # Assert
    assert set(torch.load(checkpoint / "weights.pt", weights_only=True)) == {
        "current",
        "optimizer",
        "rng",
    }
    assert set(torch.load(ordinary / "weights.pt", weights_only=True)) == {"current"}


@pytest.mark.parametrize("location", ["current", "optimizer"])
def test_checkpoint_rejects_nonfinite_tensor_payload(write_sequences, tmp_path, location):
    # Arrange
    _, model, state = checkpoint_parts(write_sequences)
    path = tmp_path / "nonfinite"
    artifacts.save_model(model, path, training_state=state)
    weights = torch.load(path / "weights.pt", weights_only=True)
    if location == "current":
        next(iter(weights["current"].values())).flatten()[0] = float("nan")
    else:
        weights["optimizer"] = {"state": {0: {"exp_avg": torch.tensor(float("inf"))}}}
    torch.save(weights, path / "weights.pt")

    # Act / Assert
    with pytest.raises(ValueError, match="nonfinite"):
        artifacts.load_model(path)


@pytest.mark.parametrize("missing", ["optimizer", "rng"])
def test_checkpoint_rejects_incomplete_runtime_payload(write_sequences, tmp_path, missing):
    # Arrange
    _, model, state = checkpoint_parts(write_sequences)
    path = tmp_path / "incomplete"
    artifacts.save_model(
        model, path, training_state=state, training_payload={"optimizer": {}, "rng": {}}
    )
    weights = torch.load(path / "weights.pt", weights_only=True)
    del weights[missing]
    torch.save(weights, path / "weights.pt")

    # Act / Assert
    with pytest.raises(ValueError, match="optimizer.*RNG|RNG.*optimizer"):
        artifacts.load_model(path)


def test_current_checkpoint_rejects_duplicate_histories(write_sequences, tmp_path):
    # Arrange
    _, model, state = checkpoint_parts(write_sequences)
    path = tmp_path / "duplicate"
    artifacts.save_model(model, path, training_state=state)
    metadata = read_metadata(path)
    metadata["history"] = []
    OmegaConf.save(OmegaConf.create(metadata), path / "metadata.yaml")

    # Act / Assert
    with pytest.raises(ValueError, match="histor"):
        artifacts.load_model(path)


def test_runtime_histories_are_copied_independently_from_resume_state(write_sequences, tmp_path):
    # Arrange
    data, model, _ = checkpoint_parts(write_sequences)
    state = state_tests.make_state(
        data,
        format_version=3,
        stage_id="finetune",
        history=[dict(stage_id="parent", epoch=1, training_mse=None, optimizer_steps=0)],
        train_history=[dict(stage_id="parent", statistics={"skipped_updates": 2})],
        validation_history=[dict(stage_id="parent", weighted_pearson=0.3)],
        provenance={"parent": "parent-artifact"},
    )
    path = tmp_path / "runtime-history"
    artifacts.save_model(model, path, training_state=state)

    # Act
    loaded = artifacts.load_model(path)
    loaded.train_history[0]["statistics"]["skipped_updates"] = 999
    loaded.validation_history[0]["weighted_pearson"] = -0.5
    loaded.provenance["parent"] = "changed"

    # Assert
    assert loaded.stage_id == "finetune"
    assert loaded.history[0].training_mse is None
    assert loaded.history[0].stage_id == "parent"
    assert loaded._resume_state.train_history[0]["statistics"]["skipped_updates"] == 2
    assert loaded._resume_state.validation_history[0]["weighted_pearson"] == 0.3
    assert loaded._resume_state.provenance == {"parent": "parent-artifact"}
