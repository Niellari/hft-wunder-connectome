"""Residual readout behavior and compatibility for DeepLOB v6."""

import numpy as np
import pytest
import torch
from hydra.utils import instantiate
from test_deeplob import small_model, small_network
from test_deeplob_features import preset


@pytest.mark.parametrize("factory", [small_model, small_network])
@pytest.mark.parametrize(
    "changes",
    [
        {"use_fast_head": 1},
        {"use_fast_head": "true"},
        {"fast_head_hidden_size": 0},
        {"fast_head_hidden_size": True},
    ],
)
def test_invalid_fast_head_configuration_is_rejected(factory, changes):
    # Arrange / Act / Assert
    with pytest.raises(ValueError):
        factory(**changes)


@pytest.mark.parametrize("reset", [False, True])
def test_zero_fast_head_preserves_legacy_prediction_after_creation_or_reset(reset):
    # Arrange
    torch.manual_seed(17)
    legacy = small_model()
    torch.manual_seed(17)
    residual = small_model(use_fast_head=True, fast_head_hidden_size=5)
    if reset:
        with torch.no_grad():
            residual.network.fast_head[-1].weight.fill_(1)
            residual.network.fast_head[-1].bias.fill_(1)
        legacy.reset_parameters(43)
        residual.reset_parameters(43)
    x = torch.randn(2, 17, 112)

    # Act
    with torch.no_grad():
        expected, old_state = legacy.network(x, legacy.network.initial_state(2))
        actual, new_state = residual.network(x, residual.network.initial_state(2))

    # Assert
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert len(old_state) == len(new_state)
    for old, new in zip(old_state, new_state, strict=True):
        torch.testing.assert_close(new, old, rtol=0, atol=0)


def test_fast_branch_changes_prediction_without_lstm_readout():
    # Arrange
    network = small_network(use_fast_head=True)
    with torch.no_grad():
        network.head.weight.zero_()
        network.head.bias.zero_()
        network.fast_head[-1].bias.copy_(torch.tensor([0.25, -0.5]))
    x = torch.randn(2, 11, 112)

    # Act
    output, _ = network(x, network.initial_state(2))

    # Assert
    torch.testing.assert_close(output, torch.tensor([0.25, -0.5]).expand(2, 11, 2))


def test_fast_branch_receives_same_representation_as_lstm():
    # Arrange
    network = small_network(use_fast_head=True)
    inputs = {}
    a = network.lstm.register_forward_pre_hook(lambda _, args: inputs.update(lstm=args[0]))
    b = network.fast_head.register_forward_pre_hook(lambda _, args: inputs.update(fast=args[0]))
    x = torch.randn(1, 9, 112)

    # Act
    network(x, network.initial_state(1))
    a.remove()
    b.remove()

    # Assert
    torch.testing.assert_close(inputs["fast"], inputs["lstm"], rtol=0, atol=0)


@pytest.mark.parametrize("zero_output", [False, True])
def test_fast_head_receives_gradients(zero_output):
    # Arrange
    network = small_network(use_fast_head=True)
    if not zero_output:
        with torch.no_grad():
            network.fast_head[-1].weight.fill_(0.1)
    x = torch.randn(2, 15, 112)

    # Act
    output, _ = network(x, network.initial_state(2))
    output.sum().backward()

    # Assert
    assert network.fast_head[-1].weight.grad.abs().sum() > 0
    assert torch.isfinite(network.fast_head[-1].weight.grad).all()
    if not zero_output:
        assert network.fast_head[0].weight.grad.abs().sum() > 0


def test_nonzero_fast_head_is_causal_and_chunk_invariant():
    # Arrange
    network = small_network(use_fast_head=True).eval()
    with torch.no_grad():
        network.fast_head[-1].weight.fill_(0.2)
    x = torch.randn(1, 37, 112)
    changed = x.clone()
    changed[:, 19:] += 10

    # Act
    with torch.no_grad():
        full, full_state = network(x, network.initial_state(1))
        future, _ = network(changed, network.initial_state(1))
        state = network.initial_state(1)
        chunks = []
        for start in range(0, 37, 7):
            out, state = network(x[:, start : start + 7], state)
            chunks.append(out)
        step_state = network.initial_state(1)
        steps = []
        for row in x.split(1, dim=1):
            out, step_state = network(row, step_state)
            steps.append(out)

    # Assert
    torch.testing.assert_close(future[:, :19], full[:, :19])
    torch.testing.assert_close(torch.cat(chunks, 1), full, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(torch.cat(steps, 1), full, rtol=1e-4, atol=1e-5)
    for a, b, c in zip(full_state, state, step_state, strict=True):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(a, c, rtol=1e-4, atol=1e-5)


def test_v6_inherits_v5_features_and_builds_fast_readout():
    # Arrange
    cfg = preset("v6")

    # Act
    model = instantiate(cfg)

    # Assert
    assert len(model.architecture["extra_feature_names"]) == 94
    assert model.network.fast_head[0].in_features == 112
    assert model.network.fast_head[0].out_features == 32
    assert len(model.network.initial_state(1)) == 7
    assert model.architecture["use_fast_head"] is True
    assert model.architecture["fast_head_hidden_size"] == 32


@pytest.mark.parametrize("enabled", [False, True])
def test_nonzero_fast_readout_survives_artifact_roundtrip(tmp_path, enabled):
    # Arrange
    from hft.models import load_model

    model = small_model(use_fast_head=enabled, fast_head_hidden_size=5)
    model.fitted = True
    if enabled:
        with torch.no_grad():
            model.network.fast_head[-1].weight.fill_(0.1)
            model.network.fast_head[-1].bias.fill_(0.25)
    row = np.ones(112, dtype=np.float32)
    expected = model.create_predictor().predict_step(row)

    # Act
    model.save(tmp_path / "artifact")
    loaded = load_model(tmp_path / "artifact")
    actual = loaded.create_predictor().predict_step(row)

    # Assert
    np.testing.assert_allclose(actual, expected, rtol=0, atol=0)
    if enabled:
        assert loaded.architecture["fast_head_hidden_size"] == 5
    else:
        assert "use_fast_head" not in loaded.architecture
