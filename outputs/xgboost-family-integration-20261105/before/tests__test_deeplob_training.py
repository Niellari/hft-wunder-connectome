"""Shared training and artifact contracts exercised with DeepLOB."""

from dataclasses import replace

import numpy as np
import pytest
import torch
from test_deeplob import small_model

from hft.data import SequenceDataset
from hft.models import TrainingConfig, load_model


@pytest.mark.parametrize("version", ["v4", "v5"])
def test_augmented_model_trains_and_roundtrips_artifact(write_sequences, tmp_path, version):
    # Arrange
    from test_deeplob_features import preset

    from hft.utils import FEATURE_COLUMNS

    def varying(columns):
        for name in FEATURE_COLUMNS:
            columns[name] += np.sin(columns["step_in_seq"] / 17).astype(np.float32)

    batch = next(iter(SequenceDataset(write_sequences(ids=(11,), change=varying))))
    model = small_model(
        early_temporal_layers=0,
        late_temporal_layers=1,
        auxiliary_encoder="mlp",
        grouped_instruments=True,
        extra_feature_names=list(preset(version).extra_feature_names),
    )
    indices = model.network.extra_branch.source_indices.clone()

    # Act
    model.fit([batch], training=TrainingConfig(chunk_length=1000, log_every_sequences=0))
    model.save(tmp_path / "artifact")
    loaded = load_model(tmp_path / "artifact")
    expected, actual = model.create_predictor(), loaded.create_predictor()
    for row in batch.features[:131]:
        np.testing.assert_array_equal(actual.predict_step(row), expected.predict_step(row))

    # Assert
    assert loaded.architecture == model.architecture
    torch.testing.assert_close(model.network.extra_branch.source_indices, indices, rtol=0, atol=0)
    assert model.network.extra_branch.mlp[0].weight.grad.abs().sum() > 0
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.network.parameters())
    for value in loaded.network.initial_state(1):
        assert torch.count_nonzero(value) == 0


def test_extra_branch_fresh_reset_preserves_indices_and_reproduces_parameters():
    # Arrange
    names = ["p_ema_4_i0_p0", "vt_delta_16_i1_v4"]
    model = small_model(extra_feature_names=names)
    index = model.network.extra_branch.source_indices.clone()

    # Act
    model.reset_parameters(19)
    first = {name: value.clone() for name, value in model.network.state_dict().items()}
    model.reset_parameters(19)

    # Assert
    torch.testing.assert_close(model.network.extra_branch.source_indices, index, rtol=0, atol=0)
    for name, value in model.network.state_dict().items():
        torch.testing.assert_close(value, first[name], rtol=0, atol=0)


@pytest.mark.parametrize("late,auxiliary", [(2, "cnn"), (1, "mlp")])
def test_configurable_model_trains_saves_and_loads(write_sequences, tmp_path, late, auxiliary):
    # Arrange
    batch = next(iter(SequenceDataset(write_sequences(ids=(11,)))))
    model = small_model(
        early_temporal_layers=0,
        late_temporal_layers=late,
        auxiliary_encoder=auxiliary,
        grouped_instruments=True,
    )

    # Act
    model.fit([batch], training=TrainingConfig(chunk_length=5000, log_every_sequences=0))
    model.save(tmp_path / "artifact")
    loaded = load_model(tmp_path / "artifact")

    # Assert
    assert loaded.architecture == model.architecture
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.network.parameters())
    expected = model.create_predictor()
    actual = loaded.create_predictor()
    for row in batch.features[:7]:
        np.testing.assert_array_equal(expected.predict_step(row), actual.predict_step(row))


def test_old_artifact_without_new_hyperparameters_loads_as_v1(tmp_path):
    # Arrange
    from omegaconf import OmegaConf

    model = small_model()
    model.fitted = True
    model.save(tmp_path / "artifact")
    path = tmp_path / "artifact/metadata.yaml"
    metadata = OmegaConf.load(path)
    for field in (
        "early_temporal_layers",
        "late_temporal_layers",
        "auxiliary_encoder",
        "grouped_instruments",
    ):
        metadata.architecture.pop(field, None)
    OmegaConf.save(metadata, path)

    # Act
    loaded = load_model(tmp_path / "artifact")

    # Assert
    assert len(loaded.network.initial_state(1)) == 23
    for name, value in model.network.state_dict().items():
        torch.testing.assert_close(value, loaded.network.state_dict()[name], rtol=0, atol=0)


def test_training_masks_warmup_and_resets_projection(write_sequences, tmp_path):
    # Arrange
    batch = next(iter(SequenceDataset(write_sequences(ids=(11,)))))
    altered = batch.targets.copy()
    altered[:99] = 1e4
    config = TrainingConfig(chunk_length=1000, log_every_sequences=0)
    model = small_model()
    initial = []

    def capture(network, _):
        if not initial:
            initial.extend(b.projection.weight.detach().clone() for b in network.encoders)

    hook = model.network.register_forward_pre_hook(capture)

    # Act
    model.fit([batch], training=config)
    hook.remove()
    other = small_model().fit([replace(batch, targets=altered)], training=config)
    model.save(tmp_path / "artifact")
    loaded = load_model(tmp_path / "artifact")

    # Assert
    for matrix in initial:
        torch.testing.assert_close(matrix, torch.eye(len(matrix)))
    assert any(
        not torch.equal(b.projection.weight, torch.eye(b.projection.in_features))
        for b in model.network.encoders
    )
    for name, value in model.network.state_dict().items():
        assert torch.isfinite(value).all()
        torch.testing.assert_close(value, other.network.state_dict()[name], rtol=0, atol=0)
        torch.testing.assert_close(value, loaded.network.state_dict()[name], rtol=0, atol=0)
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.network.parameters())
    assert {p.name for p in (tmp_path / "artifact").iterdir()} == {"metadata.yaml", "weights.pt"}
    np.testing.assert_array_equal(
        model.create_predictor().predict_step(batch.features[0]),
        loaded.create_predictor().predict_step(batch.features[0]),
    )


def test_group_training_carries_and_detaches_all_states(write_sequences):
    # Arrange
    batches = tuple(SequenceDataset(write_sequences()))
    model = small_model()
    states = []

    def capture(_, args, result):
        incoming = args[1]
        assert all(v.grad_fn is None for v in incoming)
        states.append(
            (tuple(v.clone() for v in incoming), tuple(v.detach().clone() for v in result[1]))
        )

    hook = model.network.register_forward_hook(capture)

    # Act
    model.fit(
        batches, training=TrainingConfig(batch_size=2, chunk_length=5000, log_every_sequences=0)
    )
    hook.remove()

    # Assert
    assert len(states) == 4
    assert all(torch.count_nonzero(v) == 0 for v in states[0][0])
    assert states[0][0][-1].shape[1] == 2
    for previous, current in zip(states, states[1:]):
        for expected, actual in zip(previous[1], current[0], strict=True):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("grouped,auxiliary", [(False, "cnn"), (True, "cnn"), (True, "mlp")])
def test_resume_keeps_projection_weights(
    write_sequences, tmp_path, monkeypatch, grouped, auxiliary
):
    # Arrange
    data = SequenceDataset(write_sequences())
    validation = data.select([11])
    config = TrainingConfig(
        chunk_length=2000,
        validation_every_batches=1,
        validation_sample_batches=1,
        log_every_sequences=0,
    )
    model = small_model(
        grouped_instruments=grouped,
        auxiliary_encoder=auxiliary,
        early_temporal_layers=0 if grouped else 2,
        late_temporal_layers=1 if auxiliary == "mlp" else 2,
    )
    original_save = model._save_checkpoint

    def interrupt(path, state, **reports):
        original_save(path, state, **reports)
        if state.train_batches_seen == 1:
            raise RuntimeError("test interruption")

    monkeypatch.setattr(model, "_save_checkpoint", interrupt)

    # Act
    with pytest.raises(RuntimeError, match="test interruption"):
        model.fit(data, val_data=validation, training=config, checkpoint_dir=tmp_path / "old")
    checkpoint = tmp_path / "old" / "batch-0000000001"
    before = {p.name: p.read_bytes() for p in checkpoint.iterdir()}
    loaded = load_model(checkpoint)

    def projection_weights(network):
        from hft.models.deeplob import _IdentityProjection

        return [
            m.weight.detach().clone()
            for m in network.modules()
            if isinstance(m, _IdentityProjection)
        ]

    projection = projection_weights(loaded.network)
    cursor = loaded._resume_state
    observed = []

    def capture(network, _):
        if not observed:
            observed.extend(projection_weights(network))

    hook = loaded.network.register_forward_pre_hook(capture)
    loaded.fit(data, val_data=validation, training=config, checkpoint_dir=tmp_path / "new")
    hook.remove()
    final = load_model(tmp_path / "new" / "batch-0000000002")

    # Assert
    assert cursor.next_batch_index == 1 and cursor.train_batches_seen == 1
    assert cursor.next_seq_ix == 22 and cursor.validation_seq_ids == [11]
    for expected, actual in zip(projection, observed, strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert before == {p.name: p.read_bytes() for p in checkpoint.iterdir()}
    assert final._resume_state.train_batches_seen == 2
    assert final._resume_state.validation_seq_ids == [11]
    assert final._resume_best_weights is not None
    for name, value in loaded.network.state_dict().items():
        torch.testing.assert_close(value, final._resume_best_weights[name])
