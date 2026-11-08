import pytest
import torch

from hft.models import training


@pytest.mark.parametrize(
    "kind,expected", [("constant", [1, 1, 1]), ("linear", [1, 0.5, 0]), ("cosine", [1, 0.5, 0])]
)
def test_schedule_counts_only_successful_updates(kind, expected):
    # Arrange
    parameter = torch.nn.Parameter(torch.ones(1))
    config = training.TrainingConfig(
        learning_rate=1.0, scheduler={"kind": kind, "decay_updates": 2}
    )
    optimizer = training.ScheduledAdamW([parameter], config)
    values = [optimizer.param_groups[0]["lr"]]

    # Act
    for _ in range(2):
        parameter.grad = torch.ones_like(parameter)
        optimizer.step()
        values.append(optimizer.param_groups[0]["lr"])

    # Assert
    assert values == pytest.approx(expected)
    assert optimizer.schedule_updates == 2


def test_scheduler_requires_explicit_horizon():
    # Arrange / Act / Assert
    with pytest.raises(ValueError, match="decay_updates"):
        training.TrainingConfig(scheduler={"kind": "cosine"})
