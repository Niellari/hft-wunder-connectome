import logging

import numpy as np
import pytest
import torch

import hft.models.gru as gru_module
from hft.data.datasets import SequenceBatch
from hft.models.training import TrainingConfig


def test_fit_handles_large_finite_gradients(monkeypatch, caplog):
    # Arrange
    network_type = gru_module.GRUNetwork

    class LargeGradientNetwork(network_type):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            for parameter in self.gru.parameters():
                parameter.register_hook(lambda gradient: torch.full_like(gradient, 1e21))

    monkeypatch.setattr(gru_module, "GRUNetwork", LargeGradientNetwork)
    original_step = torch.optim.AdamW.step
    observed_norms = []

    def observed_step(optimizer, *args, **kwargs):
        gradients = [
            parameter.grad.double().flatten()
            for group in optimizer.param_groups
            for parameter in group["params"]
            if parameter.grad is not None
        ]
        norm = torch.linalg.vector_norm(torch.cat(gradients)).item()
        observed_norms.append(norm)
        assert 0 < norm <= 1.00001
        return original_step(optimizer, *args, **kwargs)

    monkeypatch.setattr(torch.optim.AdamW, "step", observed_step)
    steps = np.arange(20_000)
    batch = SequenceBatch(
        seq_ix=11,
        steps=steps,
        features=np.zeros((20_000, 112), dtype=np.float32),
        targets=np.full((20_000, 2), 0.2, dtype=np.float32),
        need_prediction=steps >= 99,
        is_scored=None,
    )
    # Act
    with caplog.at_level(logging.DEBUG, logger="hft.models.training"):
        model = gru_module.GRUModel(hidden_size=2, num_layers=1).fit(
            [batch], training=TrainingConfig(chunk_length=1000)
        )

    # Assert
    assert len(observed_norms) == 20
    assert model.fitted
    assert np.isfinite(model.history[0].training_mse)
    assert all(torch.isfinite(parameter).all() for parameter in model.network.parameters())
    assert "epoch=1 seq_ix=11 start=0 stop=1000" in caplog.text
    assert "loss=" in caplog.text
    assert "grad_norm=" in caplog.text
    first_message = next(
        record.getMessage() for record in caplog.records if record.name == "hft.models.training"
    )
    assert float(first_message.split("grad_norm=")[1]) > 1e21


def test_large_finite_gradients_are_clipped_without_changing_dtype():
    parameter = torch.nn.Parameter(torch.zeros(2))
    parameter.grad = torch.tensor([3e20, 4e20])
    assert torch.isinf(parameter.grad.norm())
    norm = gru_module._clip_grad_norm_float64_([parameter], 1.0)
    assert norm.dtype == torch.float64
    assert norm.item() == pytest.approx(5e20, rel=1e-6)
    assert parameter.grad.dtype == torch.float32
    torch.testing.assert_close(parameter.grad, torch.tensor([0.6, 0.8]))


def test_ordinary_clipping_matches_pytorch():
    actual = torch.nn.Parameter(torch.zeros(2))
    expected = torch.nn.Parameter(torch.zeros(2))
    actual.grad = torch.tensor([3.0, 4.0])
    expected.grad = actual.grad.clone()
    norm = gru_module._clip_grad_norm_float64_([actual], 1.0)
    expected_norm = torch.nn.utils.clip_grad_norm_([expected], 1.0)
    assert norm.item() == pytest.approx(expected_norm.item())
    torch.testing.assert_close(actual.grad, expected.grad)


def test_clipping_near_float32_limit_preserves_small_scale_precision():
    parameter = torch.nn.Parameter(torch.zeros(128))
    parameter.grad = torch.full_like(parameter, torch.finfo(torch.float32).max)
    norm = gru_module._clip_grad_norm_float64_([parameter], 1.0)
    assert torch.isfinite(norm)
    torch.testing.assert_close(
        parameter.grad,
        torch.full_like(parameter, 128**-0.5),
        rtol=1e-6,
        atol=0,
    )


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_gradients_are_rejected_before_any_scaling(bad_value):
    finite_parameter = torch.nn.Parameter(torch.zeros(2))
    finite_parameter.grad = torch.tensor([3.0, 4.0])
    bad_parameter = torch.nn.Parameter(torch.zeros(1))
    bad_parameter.grad = torch.tensor([bad_value])
    with pytest.raises(RuntimeError, match="non-finite"):
        gru_module._clip_grad_norm_float64_([finite_parameter, bad_parameter], 1.0)
    torch.testing.assert_close(finite_parameter.grad, torch.tensor([3.0, 4.0]))


def test_empty_or_small_gradients_are_preserved():
    assert gru_module._clip_grad_norm_float64_([], 1.0).item() == 0
    parameter = torch.nn.Parameter(torch.zeros(2))
    parameter.grad = torch.tensor([0.1, 0.2])
    before = parameter.grad.clone()
    gru_module._clip_grad_norm_float64_([parameter], 1.0)
    torch.testing.assert_close(parameter.grad, before, rtol=0, atol=0)
