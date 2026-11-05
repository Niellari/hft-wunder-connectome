"""Independent causal feature oracle and augmented DeepLOB contracts."""

from pathlib import Path

import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate

from hft.utils import FEATURE_COLUMNS


def preset(version):
    root = Path(__file__).resolve().parents[1] / "src/hft/configs"
    with initialize_config_dir(config_dir=str(root), version_base=None):
        return compose(
            config_name="workflow",
            overrides=["~models/gru@model", f"+models/deeplob@model={version}"],
        ).model


def oracle(raw, names):
    """Calculate each derivative independently on a complete batch."""
    output = np.zeros((*raw.shape[:2], len(names)), np.float32)
    for column, name in enumerate(names):
        family, kind, horizon, source = name.split("_", 3)
        values = raw[:, :, FEATURE_COLUMNS.index(source)]
        horizon = int(horizon)
        if kind == "delta":
            output[:, horizon:, column] = values[:, horizon:] - values[:, :-horizon]
        else:
            increments = np.zeros_like(values)
            increments[:, 1:] = np.diff(values, axis=1)
            alpha = np.float32(2 / (horizon + 1))
            average = np.zeros(len(raw), np.float32)
            for step in range(raw.shape[1]):
                average = alpha * increments[:, step] + (1 - alpha) * average
                output[:, step, column] = average
    return output


@pytest.mark.parametrize("version", ["v4", "v5"])
def test_chunk_feature_operation_growth_is_sublinear(version):
    # Arrange
    from torch.utils._python_dispatch import TorchDispatchMode

    from hft.models.deeplob import _CausalFeatureBranch

    class OperationCounter(TorchDispatchMode):
        def __init__(self):
            super().__init__()
            self.count = 0

        def __torch_dispatch__(self, function, types, args=(), kwargs=None):
            self.count += 1
            return function(*args, **(kwargs or {}))

    branch = _CausalFeatureBranch(list(preset(version).extra_feature_names))
    raw = torch.from_numpy(np.random.default_rng(19).normal(size=(2, 512, 112)).astype(np.float32))
    counts = []

    # Act
    for length in (64, 512):
        state = branch.initial_state(2)
        counter = OperationCounter()
        with counter:
            branch.features(raw[:, :length], state)
        counts.append(counter.count)

    # Assert
    # An 8x longer chunk must not cause an 8x longer sequence of dispatched
    # operators. This guards vectorization without timing-dependent assertions.
    assert counts[1] < 3 * counts[0], counts


@pytest.mark.parametrize(
    "schema",
    ["v4", "v5", ["p_ema_64_i0_p8"], ["vt_delta_16_i1_v4"]],
    ids=["v4", "v5", "ema-only", "delta-only"],
)
def test_mixed_streaming_and_chunks_match_oracle_and_keep_history(schema):
    # Arrange
    from hft.models.deeplob import _CausalFeatureBranch

    names = list(preset(schema).extra_feature_names) if isinstance(schema, str) else schema
    branch = _CausalFeatureBranch(names)
    raw = np.random.default_rng(23).normal(2, 0.5, (2, 641, 112)).astype(np.float32)
    raw[0, :20] = 7
    values = torch.from_numpy(raw)
    expected = torch.from_numpy(oracle(raw, names))

    # Act
    full, full_state = branch.features(values, branch.initial_state(2))
    state = branch.initial_state(2)
    pieces = []
    for part in values.split([1, 3, 7, 16, 64, 256, 1, 128, 165], dim=1):
        result, state = branch.features(part, state)
        pieces.append(result)
    repeated, repeated_state = branch.features(values, branch.initial_state(2))
    independent, independent_state = branch.features(values[:1], branch.initial_state(1))

    # Assert
    torch.testing.assert_close(full, expected, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(torch.cat(pieces, 1), expected, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(state, full_state, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(repeated, full, rtol=0, atol=0)
    torch.testing.assert_close(repeated_state, full_state, rtol=0, atol=0)
    torch.testing.assert_close(independent, full[:1], rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(independent_state, full_state[:1], rtol=1e-5, atol=1e-6)
    assert not full.requires_grad and not state.requires_grad


@pytest.mark.parametrize("version,count", [("v4", 48), ("v5", 94)])
def test_selected_features_match_independent_oracle_across_chunks(version, count):
    # Arrange
    from hft.models.deeplob import _CausalFeatureBranch

    names = list(preset(version).extra_feature_names)
    branch = _CausalFeatureBranch(names)
    raw = np.random.default_rng(17).normal(2, 0.5, (2, 131, 112)).astype(np.float32)
    raw[0, :20] = 3  # Nonzero constant prefix must not manufacture initial deltas.
    expected = oracle(raw, names)

    # Act
    full, full_state = branch.features(torch.from_numpy(raw), branch.initial_state(2))
    state = branch.initial_state(2)
    pieces = []
    for chunk in torch.from_numpy(raw).split([1, 3, 7, 16, 100, 4], dim=1):
        values, state = branch.features(chunk, state)
        pieces.append(values)

    # Assert
    assert len(names) == len(set(names)) == count
    np.testing.assert_allclose(full.numpy(), expected, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(torch.cat(pieces, dim=1), full, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(state, full_state, rtol=1e-5, atol=1e-6)
    assert not state.requires_grad
    assert torch.isfinite(state).all()


@pytest.mark.parametrize(
    "names",
    [
        ["vt_ema_16_i0_v4"] * 2,
        ["p_ema_16_i0_v4"],
        ["vt_ema_64_i0_v4"],
        ["vt_delta_3_i0_v4"],
        ["vt_delta_4_i0_p0"],
        ["p_ema_4_i0_p99"],
        ["p_ema_04_i0_p0"],
        [1],
        "vt_ema_16_i0_v4",
    ],
)
def test_feature_schema_rejects_ambiguous_or_invalid_names(names):
    # Arrange
    from hft.models.deeplob import _CausalFeatureBranch

    # Act / Assert
    with pytest.raises(ValueError):
        _CausalFeatureBranch(names)


@pytest.mark.parametrize(
    "version,count,parameters,state_size", [("v4", 48, 92266, 570), ("v5", 94, 93738, 930)]
)
def test_augmented_presets_preserve_causal_chunked_network(version, count, parameters, state_size):
    # Arrange
    model = instantiate(preset(version))
    network = model.network.eval()
    raw = torch.randn(2, 35, 112)
    changed = raw.clone()
    changed[:, 19:] += 5

    # Act
    with torch.inference_mode():
        expected, expected_state = network(raw, network.initial_state(2))
        altered, _ = network(changed, network.initial_state(2))
        state = network.initial_state(2)
        parts = []
        for chunk in raw.split([1, 3, 7, 16, 8], dim=1):
            value, state = network(chunk, state)
            parts.append(value)
        independent, independent_state = network(raw[:1], network.initial_state(1))

    # Assert
    assert len(model.architecture["extra_feature_names"]) == count
    assert sum(p.numel() for p in network.parameters()) == parameters
    assert len(state) == 7 and state[-3].shape == (2, 1, 1, state_size)
    assert network.lstm.input_size == 112
    torch.testing.assert_close(torch.cat(parts, 1), expected, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(altered[:, :19], expected[:, :19], rtol=0, atol=0)
    torch.testing.assert_close(independent, expected[:1], rtol=1e-4, atol=1e-5)
    for value, reference in zip(state, expected_state, strict=True):
        torch.testing.assert_close(value, reference, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(independent_state[-3], expected_state[-3][:1], rtol=0, atol=0)


def test_disabled_branch_retains_legacy_artifact_architecture():
    # Arrange
    from hft.models.deeplob import DeepLOBModel

    default = DeepLOBModel()

    # Act
    disabled = DeepLOBModel(extra_feature_names=())

    # Assert
    assert disabled.architecture == default.architecture
    assert not any(name.startswith("extra_") for name in disabled.architecture)
    assert disabled.network.state_dict().keys() == default.network.state_dict().keys()


def test_feature_history_resets_and_never_reads_future():
    # Arrange
    from hft.models.deeplob import _CausalFeatureBranch

    branch = _CausalFeatureBranch(["vt_delta_16_i0_v4", "p_ema_64_i1_p9"])
    raw = torch.randn(1, 71, 112)
    changed = raw.clone()
    changed[:, 20:] += 17

    # Act
    before, _ = branch.features(raw, branch.initial_state(1))
    after, _ = branch.features(changed, branch.initial_state(1))
    branch.features(raw, branch.initial_state(1))
    repeated, state = branch.features(changed, branch.initial_state(1))

    # Assert
    torch.testing.assert_close(before[:, :20], after[:, :20], rtol=0, atol=0)
    torch.testing.assert_close(repeated, after, rtol=0, atol=0)
    assert torch.count_nonzero(repeated[:, 0]) == 0
    assert not state.requires_grad


@pytest.mark.parametrize("size", [0, -1, True, 1.5])
def test_extra_branch_rejects_invalid_embedding_dimensions(size):
    # Arrange
    from hft.models.deeplob import DeepLOBModel

    # Act / Assert
    with pytest.raises(ValueError):
        DeepLOBModel(extra_feature_names=["p_ema_4_i0_p0"], extra_hidden_size=size)
