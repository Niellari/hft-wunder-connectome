"""Device inference, isolated validation and checkpoint comparison contracts."""

import random
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from hft.data.datasets import SequenceBatch
from hft.models import DeepLOBModel, GRUModel
from hft.models.base import PyTorchModel


@pytest.fixture(autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def make_batch(seq_ix, width=1):
    steps = np.arange(20_000)
    features = np.full((20_000, width), seq_ix, np.float32)
    targets = np.column_stack((np.sin(steps / 150), np.cos(steps / 90))).astype(np.float32)
    return SequenceBatch(
        seq_ix, steps, features, targets, steps >= 99, (steps >= 99) & (steps % 3 == 0)
    )


class CumulativeNetwork(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.ones(()))

    def initial_state(self, batch_size):
        return self.scale.new_zeros(batch_size, 1)

    def forward(self, features, state):
        random.random()
        np.random.random()
        torch.rand(())
        values = features[..., :1].cumsum(dim=1) * self.scale + state[:, None]
        return torch.cat((values, -values), dim=-1), values[:, -1]


class CumulativeModel(PyTorchModel):
    def __init__(self):
        super().__init__(CumulativeNetwork(), {"input_size": 1})
        self.fitted = True

    def create_predictor(self):
        raise NotImplementedError

    def fit_batch(self, *args, **kwargs):
        raise NotImplementedError


def test_device_prediction_keeps_warmup_independent_states_and_caller_context():
    # Arrange
    model = CumulativeModel()
    model.network.train()
    original = model.network.scale.detach().clone()
    python_rng, numpy_rng, torch_rng = (
        random.getstate(),
        np.random.get_state(),
        torch.get_rng_state(),
    )
    batches = [make_batch(1), make_batch(2), make_batch(3)]
    modes = torch.is_grad_enabled(), torch.is_inference_mode_enabled()

    # Act
    iterator = model.predict_on_device(batches, device="cpu", batch_size=2, chunk_length=777)
    first = next(iterator)
    remaining = list(iterator)

    # Assert
    assert (torch.is_grad_enabled(), torch.is_inference_mode_enabled()) == modes
    assert model.network.training
    assert model.network.scale.device.type == "cpu"
    torch.testing.assert_close(model.network.scale, original, rtol=0, atol=0)
    assert random.getstate() == python_rng
    assert np.random.get_state()[0] == numpy_rng[0]
    np.testing.assert_array_equal(np.random.get_state()[1], numpy_rng[1])
    assert np.random.get_state()[2:] == numpy_rng[2:]
    assert torch.equal(torch.get_rng_state(), torch_rng)
    for output, seq_ix in zip([first, *remaining], [1, 2, 3], strict=True):
        assert output.seq_ix == seq_ix
        np.testing.assert_array_equal(output.predictions[99], [100 * seq_ix, -100 * seq_ix])
        np.testing.assert_array_equal(output.predictions[-1], [20_000 * seq_ix, -20_000 * seq_ix])


def test_device_prediction_preserves_rng_during_iterator_creation():
    # Arrange
    model = CumulativeModel()
    python_rng = random.getstate()

    class Source:
        def __iter__(self):
            random.random()
            return iter([make_batch(1)])

    # Act
    outputs = list(model.predict_on_device(Source(), device="cpu", chunk_length=2000))

    # Assert
    assert len(outputs) == 1
    assert random.getstate() == python_rng


@pytest.mark.parametrize("kind", ["gru", "deeplob"])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_grouped_device_predictions_match_cpu_path(kind, device):
    # Arrange
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA hardware is unavailable")
    model = (
        GRUModel(hidden_size=2, num_layers=1)
        if kind == "gru"
        else DeepLOBModel(
            conv_channels=1,
            instrument_channels=1,
            auxiliary_channels=1,
            inception_channels=1,
            hidden_size=2,
            early_temporal_layers=0,
            late_temporal_layers=0,
        )
    )
    model.fitted = True
    rng = np.random.default_rng(31)
    batches = [
        replace(make_batch(seq_ix, 112), features=rng.normal(size=(20_000, 112)).astype(np.float32))
        for seq_ix in (1, 2)
    ]
    expected = list(model.predict(batches))

    # Act
    actual = list(model.predict_on_device(batches, device=device, batch_size=2, chunk_length=819))

    # Assert
    for want, got in zip(expected, actual, strict=True):
        np.testing.assert_allclose(got.predictions, want.predictions, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("kind", ["gru", "deeplob"])
def test_cuda_validation_matches_cpu_global_metric(kind):
    # Arrange
    from hft.evaluation.evaluator import evaluate

    if not torch.cuda.is_available():
        pytest.skip("CUDA hardware is unavailable")
    model = (
        GRUModel(hidden_size=2, num_layers=1)
        if kind == "gru"
        else DeepLOBModel(
            conv_channels=1,
            instrument_channels=1,
            auxiliary_channels=1,
            inception_channels=1,
            hidden_size=2,
            early_temporal_layers=0,
            late_temporal_layers=0,
        )
    )
    model.fitted = True
    rng = np.random.default_rng(31)
    batches = [
        replace(make_batch(seq_ix, 112), features=rng.normal(size=(20_000, 112)).astype(np.float32))
        for seq_ix in (1, 2)
    ]
    expected = evaluate(model, batches, split="valid", device="cpu", chunk_length=819)

    # Act
    actual = evaluate(model, batches, split="valid", device="cuda", batch_size=2, chunk_length=819)

    # Assert
    for metric in ("weighted_pearson", "t0", "t1"):
        assert actual[metric] == pytest.approx(expected[metric], abs=1e-5)
    assert actual["device"].startswith("cuda:")


@pytest.mark.parametrize("options", [{"batch_size": 0}, {"batch_size": True}, {"chunk_length": 0}])
def test_device_prediction_rejects_invalid_processing_settings(options):
    # Arrange
    model = CumulativeModel()

    # Act / Assert
    with pytest.raises(ValueError, match="positive integer"):
        list(model.predict_on_device([make_batch(1)], device="cpu", **options))


def test_device_prediction_rejects_duplicate_batches_and_restores_rng():
    # Arrange
    model = CumulativeModel()
    rng = torch.get_rng_state()

    # Act / Assert
    with pytest.raises(ValueError, match="duplicate"):
        list(model.predict_on_device([make_batch(1), make_batch(1)], device="cpu"))
    assert torch.equal(torch.get_rng_state(), rng)


def test_device_prediction_rejects_nonfinite_outputs():
    # Arrange
    model = CumulativeModel()
    with torch.no_grad():
        model.network.scale.fill_(float("nan"))

    # Act / Assert
    with pytest.raises(ValueError, match="nonfinite"):
        list(model.predict_on_device([make_batch(1)], device="cpu"))


def test_validation_inherits_processing_settings_and_supports_one_pass_input():
    # Arrange
    from hft.evaluation.evaluator import evaluate_validation

    model = CumulativeModel()
    model.fitted = False
    config = SimpleNamespace(
        device="cpu",
        batch_size=3,
        validation_device=None,
        validation_batch_size=None,
        validation_chunk_length=991,
    )

    # Act
    report = evaluate_validation(
        model,
        iter([make_batch(1), make_batch(2)]),
        epoch=2,
        train_batches_seen=5,
        artifact=None,
        scope="mini",
        training=config,
    )

    # Assert
    assert report["validation_seq_ids"] == [1, 2]
    assert report["validation_sample_batches"] == 2
    assert report["device"] == "cpu"
    assert report["batch_size"] == 3
    assert report["chunk_length"] == 991
    assert report["scope"] == "mini"
    assert not model.fitted


def test_validation_preserves_rng_and_live_model_when_input_raises():
    # Arrange
    from hft.evaluation.evaluator import evaluate_validation

    model = CumulativeModel()
    model.network.train()
    torch_rng = torch.get_rng_state()
    python_rng = random.getstate()
    numpy_rng = np.random.get_state()

    def broken_input():
        yield make_batch(1)
        raise ValueError("broken input")

    # Act / Assert
    with pytest.raises(ValueError, match="broken input"):
        evaluate_validation(
            model,
            broken_input(),
            epoch=1,
            train_batches_seen=0,
            artifact=None,
            scope="full",
            device="cpu",
            batch_size=1,
        )
    assert model.network.training
    assert torch.equal(torch.get_rng_state(), torch_rng)
    assert random.getstate() == python_rng
    np.testing.assert_array_equal(np.random.get_state()[1], numpy_rng[1])


def test_checkpoint_comparison_is_stable_and_does_not_modify_artifacts(tmp_path):
    # Arrange
    from hft.evaluation import evaluator

    model = GRUModel(hidden_size=2, num_layers=1, input_size=1)
    model.fitted = True
    paths = [tmp_path / "second", tmp_path / "first"]
    for path in paths:
        model.save(path)
    before = {str(file): file.read_bytes() for path in paths for file in path.iterdir()}
    torch_rng = torch.get_rng_state()

    # Act
    result = evaluator.evaluate_checkpoints(paths, [make_batch(1)], batch_size=2, chunk_length=2048)

    # Assert
    assert [report["artifact"] for report in result["reports"]] == [str(path) for path in paths]
    assert result["selected"]["artifact"] == str(paths[0])
    assert result["validation_seq_ids"] == [1]
    assert result["scope"] == "full"
    assert all(not report["unstable"] for report in result["reports"])
    assert torch.equal(torch.get_rng_state(), torch_rng)
    assert before == {str(file): file.read_bytes() for path in paths for file in path.iterdir()}


def test_checkpoint_comparison_rejects_changed_scoring_masks(tmp_path):
    # Arrange
    from hft.evaluation import evaluator

    model = GRUModel(hidden_size=2, num_layers=1, input_size=1)
    model.fitted = True
    paths = [tmp_path / "one", tmp_path / "two"]
    for path in paths:
        model.save(path)

    class ChangingData:
        visits = 0

        def __iter__(self):
            self.visits += 1
            batch = make_batch(1)
            if self.visits > 1:
                mask = batch.is_scored.copy()
                mask[102] = False
                batch = replace(batch, is_scored=mask)
            return iter([batch])

    # Act / Assert
    with pytest.raises(ValueError, match="same.*mask|scoring.*changed"):
        evaluator.evaluate_checkpoints(paths, ChangingData())


def test_checkpoint_comparison_excludes_failed_artifacts_from_selection(tmp_path):
    # Arrange
    from hft.evaluation.evaluator import evaluate_checkpoints

    model = GRUModel(hidden_size=2, num_layers=1, input_size=1)
    model.fitted = True
    model.save(tmp_path / "good")

    # Act
    result = evaluate_checkpoints([tmp_path / "missing", tmp_path / "good"], [make_batch(1)])

    # Assert
    assert result["selected"]["artifact"] == str(tmp_path / "good")
    assert [report["unstable"] for report in result["reports"]] == [False, True]
    assert result["reports"][1]["error"]


def test_checkpoint_comparison_reports_completed_epoch(write_sequences, tmp_path):
    # Arrange
    from test_checkpoints import checkpoint_parts, completed_state

    from hft.evaluation.evaluator import evaluate_checkpoints
    from hft.models.artifacts import save_model

    data, model, state = checkpoint_parts(write_sequences)
    state = completed_state(data, state)
    path = tmp_path / "checkpoint"
    save_model(model, path, training_state=state, best_weights=model.network.state_dict())

    # Act
    result = evaluate_checkpoints([path], data)

    # Assert
    assert result["selected"]["epoch"] == 1
    assert result["selected"]["train_batches_seen"] == 1
    assert result["selected"]["next_batch_index"] == 0
