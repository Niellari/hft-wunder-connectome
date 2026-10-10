from dataclasses import replace

import numpy as np
import pytest
import torch

from hft.data.datasets import SequenceDataset
from hft.models.training import TrainingConfig


def test_training_improves_loss_and_ignores_warmup_labels(write_sequences):
    from hft.models.gru import GRUModel

    batch = next(iter(SequenceDataset(write_sequences(ids=(11,)))))
    targets = np.full((20_000, 2), 0.2, np.float32)
    batch = replace(batch, targets=targets)
    training = TrainingConfig(epochs=2, chunk_length=1000, learning_rate=0.02)
    model = GRUModel(hidden_size=4, num_layers=1).fit([batch], training=training)
    assert model.history[-1].training_mse < model.history[0].training_mse
    altered = targets.copy()
    altered[:99] = 1e4
    other = GRUModel(hidden_size=4, num_layers=1).fit(
        [replace(batch, targets=altered)], training=training
    )
    for key, weights in model.network.state_dict().items():
        torch.testing.assert_close(weights, other.network.state_dict()[key], rtol=0, atol=0)
    runtime = model.create_predictor()
    before = runtime.predict_step(batch.features[0])
    runtime.reset()
    model.fit([replace(batch, targets=-targets)], training=training)
    np.testing.assert_array_equal(before, runtime.predict_step(batch.features[0]))


def test_training_chunk_state_carries_detaches_and_resets(write_sequences):
    from hft.models.gru import GRUModel, GRUNetwork

    batches = list(SequenceDataset(write_sequences()))
    calls = []
    original = GRUNetwork.forward

    def observing(self, x, hidden):
        incoming = hidden.detach().clone()
        assert hidden.grad_fn is None
        result = original(self, x, hidden)
        calls.append((incoming, result[1].detach().clone()))
        return result

    from unittest.mock import patch

    with patch.object(GRUNetwork, "forward", observing):
        GRUModel(hidden_size=2, num_layers=1).fit(
            batches, training=TrainingConfig(chunk_length=5000)
        )
    assert len(calls) == 8
    assert torch.count_nonzero(calls[0][0]) == 0
    assert torch.count_nonzero(calls[4][0]) == 0
    for i in [1, 2, 3, 5, 6, 7]:
        torch.testing.assert_close(calls[i][0], calls[i - 1][1])


@pytest.mark.parametrize("fault", ["empty", "iterator", "device", "targets"])
def test_fit_rejects_invalid_inputs(write_sequences, fault):
    from hft.models.gru import GRUModel

    batches = list(SequenceDataset(write_sequences(ids=(11,))))
    config = TrainingConfig(device="cuda" if fault == "device" else "cpu")
    if fault == "device" and torch.cuda.is_available():
        pytest.skip("CUDA is available")
    if fault == "targets":
        batches = [replace(batches[0], targets=None)]
    data = [] if fault == "empty" else iter(batches) if fault == "iterator" else batches
    model = GRUModel(hidden_size=2, num_layers=1)
    with pytest.raises(ValueError):
        model.fit(data, training=config)
    with pytest.raises(ValueError):
        model.save("unused")
