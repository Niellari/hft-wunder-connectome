from copy import deepcopy

import numpy as np
import pytest
import torch

from hft.data import SequenceDataset
from hft.models.gru import GRUNetwork
from hft.models.training import TrainingConfig, fit_recurrent_batch


@pytest.mark.parametrize("fault", ["output", "state", "gradient"])
def test_nonfinite_attempt_preserves_weights_and_adam(write_sequences, fault):
    # Arrange
    batch = next(iter(SequenceDataset(write_sequences(ids=(11,)))))
    network = GRUNetwork(hidden_size=2, num_layers=1)
    optimizer = torch.optim.AdamW(network.parameters())
    for parameter in network.parameters():
        parameter.grad = torch.ones_like(parameter)
    optimizer.step()
    before = deepcopy(network.state_dict())
    adam = deepcopy(optimizer.state_dict())
    handles = []
    if fault == "gradient":
        handles.append(next(network.parameters()).register_hook(lambda grad: grad * float("nan")))
    else:

        def corrupt(module, args, result):
            output, state = result
            return (
                (output * float("nan"), state)
                if fault == "output"
                else (output, state * float("nan"))
            )

        handles.append(network.register_forward_hook(corrupt))

    # Act
    result = fit_recurrent_batch(
        network, (batch,), optimizer=optimizer, training=TrainingConfig(chunk_length=20000)
    )
    for handle in handles:
        handle.remove()

    # Assert
    assert result.statistics.updates == 0
    assert result.statistics.skipped_updates == 1
    assert all(parameter.grad is None for parameter in network.parameters())
    for name, value in before.items():
        torch.testing.assert_close(network.state_dict()[name], value, rtol=0, atol=0)
    for key, state in adam["state"].items():
        for name, value in state.items():
            torch.testing.assert_close(optimizer.state_dict()["state"][key][name], value)


def test_shorter_retry_commits_only_one_update(write_sequences):
    # Arrange
    batch = next(iter(SequenceDataset(write_sequences(ids=(11,)))))
    network = GRUNetwork(hidden_size=2, num_layers=1)

    def corrupt_long(module, args, result):
        output, state = result
        return (output * float("nan"), state) if args[0].shape[1] > 10000 else result

    network.register_forward_hook(corrupt_long)
    optimizer = torch.optim.AdamW(network.parameters())

    # Act
    result = fit_recurrent_batch(
        network,
        (batch,),
        optimizer=optimizer,
        training=TrainingConfig(chunk_length=20000, stability={"mode": "retry_shorter"}),
    )

    # Assert
    assert result.statistics.updates == 1
    assert result.statistics.skipped_updates == 0
    assert np.isfinite(result.predictions[0]).all()


def test_failed_retry_excludes_unprocessed_rows(write_sequences):
    # Arrange
    batch = next(iter(SequenceDataset(write_sequences(ids=(11,)))))
    network = GRUNetwork(hidden_size=2, num_layers=1)

    def corrupt(module, args, result):
        output, state = result
        return output, state * float("nan")

    network.register_forward_hook(corrupt)

    # Act
    result = fit_recurrent_batch(
        network,
        (batch,),
        optimizer=torch.optim.AdamW(network.parameters()),
        training=TrainingConfig(chunk_length=20000, stability={"mode": "retry_shorter"}),
    )

    # Assert
    assert not result.prediction_masks[0].any()
    assert result.statistics.updates == 0
