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


@pytest.mark.parametrize("size", [1, 2, 16, 32])
def test_grouped_recurrent_training(write_sequences, size):
    # Arrange
    from hft.models.training import fit_recurrent_batch

    batch = next(iter(SequenceDataset(write_sequences(ids=(11,)))))
    batches = tuple(
        replace(batch, seq_ix=i, features=batch.features[:, :3], feature_columns=None)
        for i in range(size)
    )

    class Network(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.head = torch.nn.Linear(3, 2)
            self.states = []

        def initial_state(self, batch_size):
            return self.head.weight.new_zeros(batch_size, 3)

        def detach_state(self, state):
            return state.detach()

        def forward(self, features, state):
            self.states.append(state.detach().clone())
            return self.head(features), state + features.sum(dim=1)

    network = Network()
    config = TrainingConfig(batch_size=size, chunk_length=10000)
    optimizer = torch.optim.AdamW(network.parameters())

    # Act
    result = fit_recurrent_batch(network, batches, optimizer=optimizer, training=config)

    # Assert
    assert len(result.predictions) == size
    assert result.predictions[0].shape == (20000, 2)
    assert result.statistics.updates == 2
    assert result.statistics.elements == size * 39802
    assert torch.count_nonzero(network.states[0]) == 0
    expected_state = torch.from_numpy(batches[0].features[:10000].astype(np.float64).sum(0)).float()
    torch.testing.assert_close(network.states[1], expected_state.expand(size, -1))


@pytest.mark.parametrize("size", [16, 32])
def test_group_stops_at_validation_boundary(size):
    # Arrange
    from hft.models.training import iter_training_groups

    # Act
    groups = list(iter_training_groups(range(1001), size, validation_every_batches=1000))

    # Assert
    assert len(groups[-2]) == 8
    assert len(groups[-1]) == 1
    assert sum(map(len, groups[:-1])) == 1000
    assert [item for group in groups for item in group] == list(range(1001))


def test_group_logging_keeps_group_size(write_sequences, log_output):
    # Arrange
    from hft.models.progress import TrainingProgress, TrainingStatistics
    from hft.models.training import BatchTrainingResult

    batch = next(iter(SequenceDataset(write_sequences(ids=(11,)))))
    batches = tuple(replace(batch, seq_ix=i) for i in range(16))
    statistics = TrainingStatistics()
    statistics.add_step(0.5, 16 * 39802, 2.0, 1.0)
    result = BatchTrainingResult(tuple(batch.targets for batch in batches), statistics)
    tracker = TrainingProgress(TrainingConfig(batch_size=16, log_every_sequences=5))
    tracker.start_epoch(1)

    # Act
    tracker.add_batch(batches, result)
    tracker.add_batch(batches, result)

    # Assert
    lines = log_output.getvalue().splitlines()
    assert len(lines) == 2
    assert "seq=16" in lines[0]
    assert "seq=32" in lines[1]
    assert tracker.total.updates == 2
    assert tracker.total.metric.blocks_seen == 32
    assert tracker.to_state()["next_log_batch"] == 35


def test_group_gradient_matches_mean(write_sequences):
    # Arrange
    from copy import deepcopy

    from hft.models.gru import GRUNetwork
    from hft.models.training import fit_recurrent_batch

    original = next(iter(SequenceDataset(write_sequences(ids=(11,)))))
    first = replace(original, features=original.features[:, :3], feature_columns=None)
    second = replace(first, seq_ix=22, features=-first.features, targets=-first.targets)
    network = GRUNetwork(hidden_size=1, num_layers=1, input_size=3)
    singles = [deepcopy(network), deepcopy(network)]
    config = TrainingConfig(chunk_length=20000, gradient_clip=1e12, batch_size=2)

    # Act
    fit_recurrent_batch(
        network,
        (first, second),
        optimizer=torch.optim.SGD(network.parameters(), lr=0),
        training=config,
    )
    for single, batch in zip(singles, (first, second), strict=True):
        fit_recurrent_batch(
            single, (batch,), optimizer=torch.optim.SGD(single.parameters(), lr=0), training=config
        )

    # Assert
    for grouped, a, b in zip(
        network.parameters(), singles[0].parameters(), singles[1].parameters(), strict=True
    ):
        torch.testing.assert_close(grouped.grad, (a.grad + b.grad) / 2, rtol=2e-4, atol=1e-5)


def test_warmup_chunk_carries_state(write_sequences):
    # Arrange
    from hft.models.gru import GRUNetwork
    from hft.models.training import fit_recurrent_batch

    batch = next(iter(SequenceDataset(write_sequences(ids=(11,)))))
    batch = replace(batch, features=batch.features[:, :3], feature_columns=None)
    network = GRUNetwork(hidden_size=1, num_layers=1, input_size=3)
    calls, steps_at_forward = [], []
    optimizer = torch.optim.SGD(network.parameters(), lr=0)
    updates = []
    optimizer.register_step_post_hook(lambda *args: updates.append(1))

    def observe(module, args, output):
        calls.append((args[1].detach().clone(), output[1].detach().clone()))
        steps_at_forward.append(len(updates))

    network.register_forward_hook(observe)

    # Act
    fit_recurrent_batch(
        network, (batch,), optimizer=optimizer, training=TrainingConfig(chunk_length=99)
    )

    # Assert
    assert steps_at_forward[:2] == [0, 0]
    torch.testing.assert_close(calls[1][0], calls[0][1])
    assert len(updates) == len(calls) - 1


def test_group_rejects_late_named_schema(write_sequences):
    # Arrange
    from hft.models.gru import GRUModel
    from hft.utils import FEATURE_COLUMNS

    batch = next(
        iter(SequenceDataset(write_sequences(ids=(11,)), feature_columns=FEATURE_COLUMNS[:3]))
    )
    unnamed = replace(batch, feature_columns=None)
    named = replace(batch, seq_ix=22)
    reordered = replace(batch, seq_ix=33, feature_columns=tuple(reversed(batch.feature_columns)))
    model = GRUModel(hidden_size=1, num_layers=1, input_size=3)
    forwards = []
    model.network.register_forward_hook(lambda *args: forwards.append(1))

    # Act / Assert
    with pytest.raises(ValueError, match="feature"):
        model.fit(
            [unnamed, named, reordered],
            training=TrainingConfig(batch_size=3, chunk_length=10000, log_every_sequences=0),
        )
    assert not forwards


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("family", ["gru", "deeplob"])
def test_cuda_reporting_transfers_are_bounded_per_group(write_sequences, family):
    # Arrange
    import logging

    from torch.utils._python_dispatch import TorchDispatchMode

    from hft.models import DeepLOBModel, GRUModel
    from hft.models.training import fit_recurrent_batch

    class Transfers(TorchDispatchMode):
        def __init__(self):
            self.copies = self.scalars = 0

        def __torch_dispatch__(self, function, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            if args and isinstance(args[0], torch.Tensor) and args[0].device.type == "cuda":
                if (
                    function == torch.ops.aten._to_copy.default
                    and str(kwargs.get("device")) == "cpu"
                ):
                    self.copies += 1
                if function == torch.ops.aten._local_scalar_dense.default:
                    self.scalars += 1
            return function(*args, **kwargs)

    batches = tuple(SequenceDataset(write_sequences(ids=(11,))))
    results, transfers = [], []
    previous = logging.getLogger("hft.models.training").level
    logging.getLogger("hft.models.training").setLevel(logging.WARNING)

    # Act
    try:
        for chunk in (1000, 5000):
            model = (
                GRUModel(hidden_size=2, num_layers=1)
                if family == "gru"
                else DeepLOBModel(
                    conv_channels=2,
                    instrument_channels=2,
                    auxiliary_channels=2,
                    inception_channels=2,
                    hidden_size=2,
                    early_temporal_layers=0,
                    late_temporal_layers=1,
                    auxiliary_encoder="mlp",
                    grouped_instruments=True,
                    extra_feature_names=["p_ema_4_i0_p0"],
                    feature_compile="off",
                )
            )
            model.network.cuda().train()
            optimizer = torch.optim.AdamW(model.network.parameters())
            counter = Transfers()
            with counter:
                result = fit_recurrent_batch(
                    model.network,
                    batches,
                    optimizer=optimizer,
                    training=TrainingConfig(device="cuda", chunk_length=chunk),
                )
            results.append(result)
            transfers.append((counter.copies, counter.scalars, 20000 // chunk))
    finally:
        logging.getLogger("hft.models.training").setLevel(previous)

    # Assert
    for result, (copies, scalars, chunks) in zip(results, transfers, strict=True):
        assert result.statistics.elements == 39802
        assert result.statistics.updates == chunks
        assert result.predictions[0].shape == (20000, 2)
        assert np.isfinite(result.predictions[0]).all()
        assert copies <= 4, transfers
        # Preserve mask/loss/norm/clipping decisions, but avoid three additional
        # scalar reporting reads on every chunk.
        assert scalars <= 4 * chunks, transfers


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("family", ["gru", "deeplob"])
@pytest.mark.parametrize("collect", [False, True])
def test_cuda_group_returns_complete_detached_reporting(
    write_sequences, monkeypatch, family, collect
):
    # Arrange
    from torch.utils._python_dispatch import TorchDispatchMode

    from hft.models import DeepLOBModel, GRUModel, training

    class Allocations(TorchDispatchMode):
        def __init__(self):
            self.prediction_buffers = 0

        def __torch_dispatch__(self, function, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            if function == torch.ops.aten.empty.memory_format and list(args[0]) == [2, 20000, 2]:
                if torch.device(kwargs.get("device", "cpu")).type == "cuda":
                    self.prediction_buffers += 1
            return function(*args, **kwargs)

    batch = next(iter(SequenceDataset(write_sequences(ids=(11,)))))
    batches = (batch, replace(batch, seq_ix=22, features=-batch.features, targets=-batch.targets))
    model = (
        GRUModel(hidden_size=2, num_layers=1)
        if family == "gru"
        else DeepLOBModel(
            conv_channels=2,
            instrument_channels=2,
            auxiliary_channels=2,
            inception_channels=2,
            hidden_size=2,
            early_temporal_layers=0,
            late_temporal_layers=1,
            auxiliary_encoder="mlp",
            grouped_instruments=True,
            extra_feature_names=["p_ema_4_i0_p0"],
            feature_compile="off",
        )
    )
    model.network.cuda().train()
    optimizer = torch.optim.AdamW(model.network.parameters())
    chunks, norms = [], []
    model.network.register_forward_hook(
        lambda net, args, result: chunks.append(result[0].detach().cpu().numpy().copy())
    )
    clip = training._clip_grad_norm_float64_

    def observe_norm(*args, **kwargs):
        result = clip(*args, **kwargs)
        norms.append(float(result))
        return result

    monkeypatch.setattr(training, "_clip_grad_norm_float64_", observe_norm)
    counter = Allocations()

    # Act
    with counter:
        result = training.fit_recurrent_batch(
            model.network,
            batches,
            optimizer=optimizer,
            training=TrainingConfig(device="cuda", batch_size=2, chunk_length=64),
            collect_predictions=collect,
        )

    # Assert
    # First chunk is warmup only; the last chunk has32 events.
    assert len(chunks) == 313 and len(norms) == 312
    assert result.statistics.updates == 312
    assert result.statistics.elements == 2 * 39802
    assert result.statistics.grad_norm_max == max(norms)
    assert result.statistics.clipped_updates == sum(value + 1e-6 > 1 for value in norms)
    assert isinstance(result.statistics.loss_total, float)
    assert result.statistics.loss_total > 0
    assert counter.prediction_buffers == int(collect)
    if collect:
        observed = np.concatenate(chunks, axis=1)
        for i, prediction in enumerate(result.predictions):
            np.testing.assert_array_equal(prediction, observed[i])
            assert prediction.dtype == np.float32 and prediction.flags.owndata
        assert not np.shares_memory(*result.predictions)
    else:
        assert result.predictions is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("fault", ["loss", "gradient", "optimizer"])
def test_cuda_reporting_preserves_failure_before_update(write_sequences, fault):
    # Arrange
    from hft.models.gru import GRUModel
    from hft.models.training import fit_recurrent_batch

    batch = next(iter(SequenceDataset(write_sequences(ids=(11,)))))
    if fault == "loss":
        batch = replace(batch, targets=np.full_like(batch.targets, 1e38))
    model = GRUModel(hidden_size=2, num_layers=1)
    model.network.cuda().train()
    optimizer = torch.optim.AdamW(model.network.parameters())
    updates = []
    optimizer.register_step_post_hook(lambda *args: updates.append(True))
    if fault == "gradient":
        next(model.network.parameters()).register_hook(
            lambda gradient: torch.full_like(gradient, float("inf"))
        )
    if fault == "optimizer":

        def fail(*args):
            raise RuntimeError("test optimizer failure")

        optimizer.register_step_pre_hook(fail)
    before = {name: value.detach().clone() for name, value in model.network.state_dict().items()}
    error = ValueError if fault == "loss" else RuntimeError
    message = (
        "nonfinite training loss"
        if fault == "loss"
        else "non-finite"
        if fault == "gradient"
        else "test optimizer failure"
    )

    # Act / Assert
    with pytest.raises(error, match=message):
        fit_recurrent_batch(
            model.network,
            (batch,),
            optimizer=optimizer,
            training=TrainingConfig(device="cuda", chunk_length=256),
        )
    assert not updates
    for name, value in model.network.state_dict().items():
        torch.testing.assert_close(value, before[name], rtol=0, atol=0)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_debug_reporting_keeps_each_selected_chunk(write_sequences, caplog, device):
    # Arrange
    import logging

    from hft.models.gru import GRUModel
    from hft.models.training import fit_recurrent_batch

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    batch = next(iter(SequenceDataset(write_sequences(ids=(11,)))))
    model = GRUModel(hidden_size=2, num_layers=1)
    model.network.to(device)
    optimizer = torch.optim.AdamW(model.network.parameters())

    # Act
    with caplog.at_level(logging.DEBUG, logger="hft.models.training"):
        result = fit_recurrent_batch(
            model.network,
            (batch,),
            optimizer=optimizer,
            training=TrainingConfig(device=device, chunk_length=5000),
            epoch=3,
        )

    # Assert
    messages = [
        record.message for record in caplog.records if record.message.startswith("Recurrent chunk:")
    ]
    assert len(messages) == 4
    assert all("epoch=3" in message and "grad_norm=" in message for message in messages)
    assert result.statistics.updates == 4
