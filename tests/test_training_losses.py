"""Selected-row objectives used by the shared recurrent trainer."""

from dataclasses import asdict
from types import SimpleNamespace

import pytest
import torch

from hft.data import SequenceDataset
from hft.models.progress import TrainingStatistics
from hft.models.training import (
    TrainingConfig,
    _compute_training_losses,
    check_resume_compatibility,
    fit_recurrent_batch,
)


def test_weighted_mse_uses_clipped_target_magnitude_as_weight():
    predictions = torch.zeros((2, 2), requires_grad=True)
    targets = torch.tensor([[1.0, 1.0], [4.0, 4.0]])

    objective, mse = _compute_training_losses(predictions, targets, name="weighted_mse")

    assert objective.item() == pytest.approx(11.0)
    assert mse.item() == pytest.approx(8.5)
    objective.backward()
    assert torch.isfinite(predictions.grad).all()


def test_tail_weighted_mse_squares_only_clipped_magnitudes_above_one():
    predictions = torch.zeros((6, 2), requires_grad=True)
    targets = torch.tensor([[0.0, 0.0], [0.5, 0.5], [1.0, 1.0],
                            [1.5, 1.5], [2.0, 2.0], [4.0, 4.0]])

    objective, mse = _compute_training_losses(
        predictions, targets, name="tail_weighted_mse"
    )

    expected = (0.5 * 0.5**2 + 1.0 + 2.25 * 1.5**2 + 4.0 * 2.0**2 + 4.0 * 4.0**2) / (
        0.5 + 1.0 + 2.25 + 4.0 + 4.0
    )
    assert objective.item() == pytest.approx(expected)
    assert mse.item() == pytest.approx(targets.square().mean().item())
    objective.backward()
    assert torch.isfinite(predictions.grad).all()


@pytest.mark.parametrize(
    ("loss_name", "expected"), [("weighted_mse", 1.5), ("tail_weighted_mse", 1.7)]
)
def test_weighted_mse_zero_weight_side_has_finite_gradient(loss_name, expected):
    predictions = torch.zeros((2, 2), requires_grad=True)
    targets = torch.tensor([[0.0, 1.0], [0.0, 2.0]])

    objective, _ = _compute_training_losses(predictions, targets, name=loss_name)
    objective.backward()

    assert objective.item() == pytest.approx(expected)
    assert torch.equal(predictions.grad[:, 0], torch.zeros(2))
    assert torch.isfinite(predictions.grad).all()


def test_training_loss_config_is_validated():
    assert TrainingConfig().loss == {"name": "mse"}
    assert TrainingConfig(loss={"name": "mse"}).loss == {"name": "mse"}
    assert TrainingConfig(loss={"name": "tail_weighted_mse"}).loss == {
        "name": "tail_weighted_mse"
    }
    for value in ({"name": "mae"}, {"name": "mse", "extra": 1}, None, "mse"):
        with pytest.raises(ValueError, match="loss"):
            TrainingConfig(loss=value)


@pytest.mark.parametrize("loss_name", ["weighted_mse", "tail_weighted_mse"])
def test_recurrent_trainer_uses_selected_weighted_objective(write_sequences, loss_name):
    batch = next(iter(SequenceDataset(write_sequences(ids=(11,)))))
    batch = batch.__class__(
        batch.seq_ix,
        batch.steps,
        batch.features[:, :2],
        batch.targets,
        batch.need_prediction,
        batch.is_scored,
        None,
    )

    class Network(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.head = torch.nn.Linear(2, 2)

        def initial_state(self, batch_size):
            return self.head.weight.new_zeros(batch_size, 1)

        def detach_state(self, state):
            return state.detach()

        def forward(self, features, state):
            return self.head(features), state

    torch.manual_seed(19)
    plain = Network()
    weighted = Network()
    weighted.load_state_dict(plain.state_dict())
    with torch.no_grad():
        input_values = torch.from_numpy(batch.features[batch.need_prediction])
        labels = torch.from_numpy(batch.targets[batch.need_prediction])
        original, _ = weighted(input_values[None], weighted.initial_state(1))
        expected_loss, expected_mse = _compute_training_losses(
            original[0], labels, name=loss_name
        )

    fit_recurrent_batch(
        plain,
        (batch,),
        optimizer=torch.optim.SGD(plain.parameters(), lr=0.01),
        training=TrainingConfig(chunk_length=20_000, loss={"name": "mse"}),
    )
    result = fit_recurrent_batch(
        weighted,
        (batch,),
        optimizer=torch.optim.SGD(weighted.parameters(), lr=0.01),
        training=TrainingConfig(chunk_length=20_000, loss={"name": loss_name}),
    )

    assert not torch.allclose(plain.head.weight, weighted.head.weight)
    assert result.statistics.loss_total / result.statistics.elements == pytest.approx(
        expected_loss.item(), rel=1e-5
    )
    assert result.statistics.mse_total / result.statistics.elements == pytest.approx(
        expected_mse.item(), rel=1e-5
    )


def test_statistics_keep_mse_separate_and_restore_legacy_state():
    statistics = TrainingStatistics()
    statistics.add_step(3.0, 4, 1.0, 2.0, mse=2.5)

    current = TrainingStatistics.from_state(statistics.to_state())
    old_state = statistics.to_state()
    del old_state["mse_total"]
    legacy = TrainingStatistics.from_state(old_state)

    assert current.loss_total == 12.0
    assert current.mse_total == 10.0
    assert legacy.mse_total == legacy.loss_total == 12.0


def test_legacy_checkpoint_without_loss_requires_explicit_mse():
    saved = asdict(TrainingConfig(epochs=2, loss={"name": "mse"}))
    del saved["loss"]
    state = SimpleNamespace(
        training_config=saved, next_epoch=1, train_source={}, validation_source=None
    )

    check_resume_compatibility(
        state,
        training=TrainingConfig(epochs=2, loss={"name": "mse"}),
        train_source={},
        validation_source=None,
    )
    for loss_name in ("weighted_mse", "tail_weighted_mse"):
        with pytest.raises(ValueError, match="loss"):
            check_resume_compatibility(
                state,
                training=TrainingConfig(epochs=2, loss={"name": loss_name}),
                train_source={},
                validation_source=None,
            )
