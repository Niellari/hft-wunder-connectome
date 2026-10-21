"""Shared training and artifact contracts exercised with DeepLOB."""

from dataclasses import replace

import numpy as np
import pytest
import torch
from test_deeplob import small_model

from hft.data import SequenceDataset
from hft.models import TrainingConfig, load_model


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


def test_resume_keeps_projection_weights(write_sequences, tmp_path, monkeypatch):
    # Arrange
    data = SequenceDataset(write_sequences())
    validation = data.select([11])
    config = TrainingConfig(
        chunk_length=2000,
        validation_every_batches=1,
        validation_sample_batches=1,
        log_every_sequences=0,
    )
    model = small_model()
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
    projection = [b.projection.weight.detach().clone() for b in loaded.network.encoders]
    cursor = loaded._resume_state
    observed = []

    def capture(network, _):
        if not observed:
            observed.extend(b.projection.weight.detach().clone() for b in network.encoders)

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
