import numpy as np
import pytest
import torch

from hft.utils import weighted_pearson


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("family", ["gru", "deeplob"])
def test_validation_uses_network_device_without_mutating_training_model(
    write_sequences, device, family
):
    # Arrange
    from hft.data import SequenceDataset
    from hft.evaluation.evaluator import evaluate_validation
    from hft.models import DeepLOBModel, GRUModel

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    data = SequenceDataset(write_sequences(ids=(11,)))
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
        )
    )
    model.network.to(device).train()
    before = {k: v.clone() for k, v in model.network.state_dict().items()}
    observed = []

    def observe(network, args):
        features, state = args
        states = state if isinstance(state, tuple) else (state,)
        observed.append((features.device.type, tuple(s.device.type for s in states)))
        assert not network.training
        assert not torch.is_grad_enabled()

    handle = model.network.register_forward_pre_hook(observe)

    # Act
    try:
        report = evaluate_validation(
            model, data, epoch=1, train_batches_seen=1, artifact=None, scope="full"
        )
    finally:
        handle.remove()

    # Assert
    assert observed
    assert all(d == device and all(s == device for s in states) for d, states in observed)
    assert report["blocks"] == 1
    assert np.isfinite(report["weighted_pearson"])
    assert not model.fitted
    assert model.network.training
    assert next(model.network.parameters()).device.type == device
    for name, value in before.items():
        torch.testing.assert_close(model.network.state_dict()[name], value, rtol=0, atol=0)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_fit_validation_follows_training_device(write_sequences, device):
    # Arrange
    from hft.data import SequenceDataset
    from hft.models import GRUModel, TrainingConfig

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    data = SequenceDataset(write_sequences(ids=(11,)))
    model = GRUModel(hidden_size=2, num_layers=1)
    observed = []

    def observe(network, args):
        observed.append((network.training, args[0].device.type))

    handle = model.network.register_forward_pre_hook(observe)

    # Act
    try:
        model.fit(
            data,
            val_data=data,
            training=TrainingConfig(device=device, chunk_length=1000, log_every_sequences=0),
        )
    finally:
        handle.remove()

    # Assert
    assert any(training for training, _ in observed)
    validation_devices = [actual for training, actual in observed if not training]
    assert validation_devices and set(validation_devices) == {device}
    assert model.history[0].validation["blocks"] == 1


def test_global_metric_matches_reference(write_sequences):
    from hft.data.datasets import SequenceDataset
    from hft.evaluation.evaluator import evaluate
    from hft.models.base import PredictionBatch

    batches = list(SequenceDataset(write_sequences()))
    rng = np.random.default_rng(42)
    predictions = [
        b.targets + rng.normal(0, 1, b.targets.shape).astype(np.float32) for b in batches
    ]

    class Model:
        def predict(self, data):
            for b, p in zip(data, predictions, strict=True):
                yield PredictionBatch(b, p)

    report = evaluate(Model(), batches, split="valid")
    masks = [b.is_scored & b.need_prediction for b in batches]
    y = np.concatenate([b.targets[m] for b, m in zip(batches, masks, strict=True)])
    p = np.concatenate([v[m] for v, m in zip(predictions, masks, strict=True)])
    expected = [weighted_pearson(y[:, i], p[:, i]) for i in range(2)]
    np.testing.assert_allclose([report["t0"], report["t1"]], expected, atol=1e-12)
    assert report["blocks"] == 2
    assert report["weighted_pearson"] == pytest.approx(np.mean(expected), abs=1e-12)


@pytest.mark.parametrize("fault", ["mask", "empty", "invalid_unscored", "stream"])
def test_evaluation_errors(write_sequences, fault):
    from hft.data.datasets import SequenceDataset
    from hft.evaluation.evaluator import evaluate
    from hft.models.base import PredictionBatch

    batches = list(SequenceDataset(write_sequences(scored=fault != "mask")))

    class Model:
        def predict(self, data):
            for b in data:
                p = b.targets.copy()
                if fault == "invalid_unscored":
                    p[100] = np.nan
                if fault == "empty":
                    b.is_scored[:] = False
                yield PredictionBatch(b, p)
                if fault == "stream":
                    raise ValueError("failed input stream")

    with pytest.raises(ValueError):
        evaluate(Model(), batches, split="valid")
    if fault == "mask":
        result = evaluate(Model(), batches, split="train", scoring_policy="need_prediction")
        assert result["selected_rows"] == 39_802
