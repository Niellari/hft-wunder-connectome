"""Behavioral checks of the causal three-branch DeepLOB network."""

import numpy as np
import pytest
import torch


def small_model(**overrides):
    from hft.models import DeepLOBModel

    values = dict(
        conv_channels=2,
        instrument_channels=4,
        auxiliary_channels=2,
        inception_channels=4,
        hidden_size=4,
    )
    return DeepLOBModel(**(values | overrides))


def small_network(**overrides):
    from hft.models.deeplob import DeepLOBNetwork

    values = dict(
        conv_channels=2,
        instrument_channels=4,
        auxiliary_channels=2,
        inception_channels=4,
        hidden_size=4,
    )
    return DeepLOBNetwork(**(values | overrides))


@pytest.mark.parametrize(
    "late,auxiliary,grouped,states,convs",
    [
        (2, "cnn", True, 9, 15),
        (1, "mlp", True, 6, 9),
        (0, "mlp", True, 5, 8),
        (2, "cnn", False, 11, 20),
        (1, "mlp", False, 7, 13),
    ],
)
def test_configurable_variants_preserve_streaming_and_causality(
    late, auxiliary, grouped, states, convs
):
    # Arrange
    network = small_network(
        early_temporal_layers=0,
        late_temporal_layers=late,
        auxiliary_encoder=auxiliary,
        grouped_instruments=grouped,
    ).eval()
    features = torch.randn(2, 13, 112)
    changed = features.clone()
    changed[:, 7:] += 3

    # Act
    with torch.inference_mode():
        expected, full_state = network(features, network.initial_state(2))
        altered, _ = network(changed, network.initial_state(2))
        state = network.initial_state(2)
        pieces = []
        for part in features.split([1, 3, 2, 7], 1):
            value, state = network(part, state)
            pieces.append(value)

    # Assert
    assert len(state) == states
    assert sum(isinstance(m, torch.nn.Conv2d) for m in network.modules()) == convs
    torch.testing.assert_close(torch.cat(pieces, 1), expected, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(altered[:, :7], expected[:, :7], rtol=0, atol=0)
    for actual, reference in zip(state, full_state, strict=True):
        torch.testing.assert_close(actual, reference, rtol=1e-4, atol=1e-5)


def test_grouped_instrument_encoder_does_not_mix_instruments():
    # Arrange
    network = small_network(early_temporal_layers=0, grouped_instruments=True).eval()
    observed = []
    hook = network.encoders[0].register_forward_hook(
        lambda _, args, result: observed.append(result[0].detach().clone())
    )
    features = torch.randn(1, 7, 112)
    changed = features.clone()
    changed[:, :, 52:104] += 10

    # Act
    network(features, network.initial_state(1))
    network(changed, network.initial_state(1))
    hook.remove()

    # Assert
    torch.testing.assert_close(observed[0][:, :4], observed[1][:, :4], rtol=0, atol=0)
    assert not torch.allclose(observed[0][:, 4:], observed[1][:, 4:])


@pytest.mark.parametrize(
    "changes",
    [
        {"early_temporal_layers": -1},
        {"late_temporal_layers": True},
        {"auxiliary_encoder": "other"},
        {"grouped_instruments": 1},
    ],
)
def test_invalid_configurable_architecture_is_rejected(changes):
    # Arrange / Act / Assert
    with pytest.raises(ValueError):
        small_network(**changes)


@pytest.mark.parametrize("projection", [True, False])
def test_permutation_reaches_each_instrument_branch(projection):
    # Arrange
    network = small_network(use_projection=projection)
    observed = []
    handles = [
        module.register_forward_pre_hook(lambda _, args: observed.append(args[0].detach()))
        for module in network.modules()
        if isinstance(module, torch.nn.Conv2d) and module.in_channels == 1
    ]
    features = torch.arange(112, dtype=torch.float32).reshape(1, 1, 112)

    # Act
    network(features, network.initial_state(1))
    for handle in handles:
        handle.remove()

    # Assert
    assert len(observed) == 3
    for offset, values in zip((0, 52), observed[:2], strict=True):
        assert values.shape == (1, 1, 1, 52)
        assert values.flatten()[:8].tolist() == [v + offset for v in (11, 33, 0, 22, 12, 34, 1, 23)]
        assert values.flatten()[-8:].tolist() == [
            v + offset for v in (44, 48, 45, 49, 46, 50, 47, 51)
        ]
        assert sorted(values.flatten().tolist()) == list(range(offset, offset + 52))
    assert observed[2].flatten().tolist() == list(range(104, 112))


def test_network_shapes_v1():
    # Arrange
    from hft.models.deeplob import DeepLOBNetwork

    network = DeepLOBNetwork().eval()
    observed = []
    handles = [
        module.register_forward_hook(lambda _, args, result: observed.append(tuple(result.shape)))
        for module in network.modules()
        if isinstance(module, torch.nn.Conv2d)
    ]

    # Act
    with torch.inference_mode():
        output, state = network(torch.zeros(2, 5, 112), network.initial_state(2))
    for handle in handles:
        handle.remove()

    # Assert
    assert output.shape == (2, 5, 2)
    assert len(state) == 23
    assert state[-1].shape == state[-2].shape == (1, 2, 64)
    assert network.lstm.input_size == 192
    assert len(observed) == 32  # Three nine-convolution encoders and five Inception convolutions.
    for shape in ((2, 16, 5, 26), (2, 16, 5, 13), (2, 32, 5, 1), (2, 16, 5, 2)):
        assert shape in observed


def test_short_chunks_match_full_pass():
    # Arrange
    torch.manual_seed(42)
    network = small_network().eval()
    features = torch.randn(2, 131, 112)

    # Act
    with torch.inference_mode():
        expected, expected_state = network(features, network.initial_state(2))
        results = []
        for lengths in ([1] * 131, [1, 2, 7, 13, 108]):
            state = network.initial_state(2)
            pieces = []
            for part in features.split(lengths, dim=1):
                output, state = network(part, state)
                pieces.append(output)
            results.append((torch.cat(pieces, dim=1), state))

    # Assert
    for actual, state in results:
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
        for value, expected_value in zip(state, expected_state, strict=True):
            torch.testing.assert_close(value, expected_value, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("training", [True, False])
def test_future_changes_do_not_change_previous_predictions(training):
    # Arrange
    network = small_network().train(training)
    with torch.no_grad():
        for name, parameter in network.named_parameters():
            parameter.fill_(0 if "bias" in name else 0.1)
    features = torch.full((1, 131, 112), 0.1)
    changed = features.clone()
    changed[:, 64:] += 10

    # Act
    with torch.no_grad():
        before, _ = network(features, network.initial_state(1))
        after, _ = network(changed, network.initial_state(1))

    # Assert
    torch.testing.assert_close(before[:, :64], after[:, :64], rtol=0, atol=0)
    assert not torch.allclose(before[:, 90:], after[:, 90:], rtol=1e-4, atol=1e-5)


def test_initial_state_dtype_and_full_detach():
    # Arrange
    network = small_network().double()
    initial = network.initial_state(2)

    # Act
    _, state = network(torch.randn(2, 7, 112, dtype=torch.float64), initial)
    detached = network.detach_state(state)

    # Assert
    assert len(initial) == len(detached) == 23
    assert all(
        value.dtype == torch.float64 and torch.count_nonzero(value) == 0 for value in initial
    )
    assert any(value.grad_fn is not None for value in state)
    for value, original in zip(detached, state, strict=True):
        torch.testing.assert_close(value, original)
        assert value.grad_fn is None


def test_group_members_have_independent_state():
    # Arrange
    network = small_network().eval()
    features = torch.randn(2, 17, 112)

    # Act
    with torch.inference_mode():
        grouped, _ = network(features, network.initial_state(2))
        independent = torch.cat(
            [network(row[None], network.initial_state(1))[0] for row in features]
        )

    # Assert
    torch.testing.assert_close(grouped, independent, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize(
    "changes",
    [
        {"conv_channels": 0},
        {"hidden_size": True},
        {"input_size": 111},
        {"use_projection": "yes"},
        {"negative_slope": float("nan")},
    ],
)
def test_invalid_architecture_is_rejected(changes):
    # Arrange / Act / Assert
    with pytest.raises(ValueError):
        small_network(**changes)


def test_predictor_snapshot_reset_and_invalid_inputs():
    # Arrange
    model = small_model()
    with pytest.raises(ValueError, match="fit|load"):
        model.create_predictor()
    model.fitted = True
    predictor = model.create_predictor()
    features = np.ones(112, np.float32)

    # Act
    first = predictor.predict_step(features)
    predictor.predict_step(features * 2)
    predictor.reset()
    with torch.no_grad():
        model.network.head.bias.add_(100)
    repeated = predictor.predict_step(features)

    # Assert
    np.testing.assert_array_equal(first, repeated)
    assert first.shape == (2,) and first.dtype == np.float32
    for invalid in (np.zeros(111), np.full(112, np.nan), np.full(112, np.inf)):
        with pytest.raises(ValueError):
            predictor.predict_step(invalid)


def test_reset_restores_identity_projection():
    # Arrange
    model = small_model()
    for branch in model.network.encoders:
        with torch.no_grad():
            branch.projection.weight.fill_(2)
            branch.projection.bias.fill_(1)

    # Act
    model.reset_parameters(42)

    # Assert
    for branch in model.network.encoders:
        torch.testing.assert_close(
            branch.projection.weight, torch.eye(branch.projection.in_features)
        )
        assert torch.count_nonzero(branch.projection.bias) == 0
    assert all(
        isinstance(b.projection, torch.nn.Identity)
        for b in small_model(use_projection=False).network.encoders
    )


def test_deeplob_rejects_external_column_reordering(write_sequences):
    # Arrange
    from dataclasses import replace

    from hft.data import SequenceDataset
    from hft.models import TrainingConfig
    from hft.utils import FEATURE_COLUMNS

    batch = next(iter(SequenceDataset(write_sequences(ids=(11,)))))
    wrong = replace(batch, feature_columns=tuple(reversed(FEATURE_COLUMNS)))
    model = small_model()
    before = {name: value.clone() for name, value in model.network.state_dict().items()}

    # Act / Assert
    with pytest.raises(ValueError, match="canonical|column"):
        model.fit([wrong], training=TrainingConfig())
    for name, value in model.network.state_dict().items():
        torch.testing.assert_close(value, before[name])
    model.fitted = True
    with pytest.raises(ValueError, match="canonical|column"):
        next(model.predict([wrong]))


def test_deeplob_predict_preserves_autograd(write_sequences):
    # Arrange
    from dataclasses import replace

    from hft.data import SequenceDataset

    batch = next(iter(SequenceDataset(write_sequences(ids=(11,)))))
    model = small_model()
    model.fitted = True
    iterator = model.predict([batch, replace(batch, seq_ix=12)])
    previous = torch.is_grad_enabled(), torch.is_inference_mode_enabled()

    # Act
    try:
        first = next(iterator)
        modes = torch.is_grad_enabled(), torch.is_inference_mode_enabled()
        value = torch.ones(2, requires_grad=True)
        value.square().sum().backward()
        second = next(iterator)
    finally:
        iterator.close()

    # Assert
    assert modes == previous
    torch.testing.assert_close(value.grad, torch.full((2,), 2.0))
    np.testing.assert_array_equal(first.predictions, second.predictions)
    predictor = model.create_predictor()
    for step in range(131):
        np.testing.assert_allclose(
            predictor.predict_step(batch.features[step]),
            first.predictions[step],
            rtol=1e-4,
            atol=1e-5,
        )
