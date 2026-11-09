from dataclasses import replace

import numpy as np
import pytest
import torch

import hft.models.gru as gru_module
import hft.models.training as training_module
from hft.data.datasets import SequenceBatch
from hft.models.training import TrainingConfig
from hft.utils import weighted_pearson


def training_batches(count):
    steps = np.arange(20_000)
    signal = np.sin(steps / 170).astype(np.float32)
    batches = []
    for index in range(count):
        features = np.zeros((20_000, 112), np.float32)
        features[:, 0] = signal + index / 4
        targets = np.column_stack((signal + index / 3, -signal - index / 5))
        targets[:99] = 1e4
        batches.append(
            SequenceBatch(
                seq_ix=100 + index * 7,
                steps=steps,
                features=features,
                targets=targets.astype(np.float32),
                need_prediction=steps >= 99,
                is_scored=(steps >= 99) & (steps % 3 == 0),
            )
        )
    return batches


def fields(line):
    return dict(item.split("=", 1) for item in line.split() if "=" in item)


@pytest.mark.parametrize("interval", [0, 5])
def test_progress_uses_loguru_once_and_keeps_validation(interval, log_output, capsys):
    # Arrange
    from hft.models.progress import TrainingProgress

    tracker = TrainingProgress(TrainingConfig(log_every_sequences=interval), emit=bool(interval))
    tracker.start_epoch(1)
    batch = training_batches(1)[0]
    report = dict(
        scope="mini",
        epoch=1,
        train_batches_seen=1,
        t0=0.1,
        t1=0.2,
        weighted_pearson=0.15,
        duration_seconds=1.25,
    )

    # Act
    tracker.add_step(0.5, 39802, 2.0)
    tracker.add_sequence(batch, batch.targets)
    tracker.finish_interval()
    tracker.validation(report)
    lines = log_output.getvalue().splitlines()

    # Assert
    assert len(lines) == (2 if interval else 1)
    assert sum("loss=" in line for line in lines) == int(bool(interval))
    assert sum("validation scope=mini" in line for line in lines) == 1
    assert "weighted_pearson=0.150000 duration=1.25s" in lines[-1]
    assert capsys.readouterr().out == ""


def observe_training(monkeypatch):
    outputs, norms, clipped = [], [], []
    original_forward = gru_module.GRUNetwork.forward
    original_clip = training_module._clip_grad_norm_float64_

    def forward(network, features, hidden):
        result = original_forward(network, features, hidden)
        if network.training:
            outputs.append(result[0][0].detach().cpu().numpy().copy())
        return result

    def clip(parameters, max_norm):
        parameters = list(parameters)
        before = [p.grad.clone() for p in parameters if p.grad is not None]
        norm = original_clip(parameters, max_norm)
        norms.append(float(norm))
        after = [p.grad for p in parameters if p.grad is not None]
        clipped.append(any(not torch.equal(a, b) for a, b in zip(before, after, strict=True)))
        return norm

    monkeypatch.setattr(gru_module.GRUNetwork, "forward", forward)
    monkeypatch.setattr(training_module, "_clip_grad_norm_float64_", clip)
    return outputs, norms, clipped


def assert_metrics(actual, batches, predictions, *, prefix=""):
    targets = np.concatenate([batch.targets[batch.need_prediction] for batch in batches])
    predicted = np.concatenate(
        [prediction[batch.need_prediction] for batch, prediction in zip(batches, predictions)]
    )
    expected_loss = np.square(predicted.astype(np.float64) - targets).mean()
    t0 = weighted_pearson(targets[:, 0], predicted[:, 0])
    t1 = weighted_pearson(targets[:, 1], predicted[:, 1])
    assert float(actual[f"{prefix}loss"]) == pytest.approx(expected_loss, rel=1e-5)
    assert float(actual[f"{prefix}wp_t0"]) == pytest.approx(t0, abs=1e-6)
    assert float(actual[f"{prefix}wp_t1"]) == pytest.approx(t1, abs=1e-6)
    assert float(actual[f"{prefix}weighted_pearson"]) == pytest.approx((t0 + t1) / 2, abs=1e-6)


def test_fit_prints_sequence_windows_and_flushes_remaining_sequences(monkeypatch, log_output):
    # Arrange
    batches = training_batches(7)
    outputs, norms, clipped = observe_training(monkeypatch)

    # Act
    model = gru_module.GRUModel(hidden_size=2, num_layers=1).fit(
        batches, training=TrainingConfig(chunk_length=1000, gradient_clip=0.2, loss={"name": "mse"})
    )
    lines = log_output.getvalue().splitlines()
    intervals = [fields(line) for line in lines if "epoch_end" not in line]

    # Assert
    assert [line["seq"] for line in intervals] == ["5", "7"]
    assert all(line["epoch"] == "1/1" for line in intervals)
    assert all("chunk=" not in line for line in lines)
    predictions = np.concatenate(outputs).reshape(7, 20_000, 2)
    for actual, begin, end in zip(intervals, (0, 5), (5, 7), strict=True):
        assert_metrics(actual, batches[begin:end], predictions[begin:end])
        assert float(actual["grad_norm_max"]) == pytest.approx(
            max(norms[begin * 20 : end * 20]), rel=1e-5
        )
        expected_pct = 100 * np.mean(clipped[begin * 20 : end * 20])
        assert float(actual["clipped"].removesuffix("%")) == pytest.approx(expected_pct, abs=0.05)
    summaries = [fields(line) for line in lines if "epoch_end" in line]
    assert len(summaries) == 1
    assert summaries[0]["seq"] == "7"
    assert_metrics(summaries[0], batches, predictions, prefix="train_")
    assert float(summaries[0]["train_loss"]) == pytest.approx(
        model.history[0].training_mse, rel=1e-5
    )
    assert summaries[0]["best_epoch"] == "1"


def test_configurable_interval_and_epoch_validation_are_reported(monkeypatch, log_output):
    # Arrange
    import hft.models.progress as progress_module

    times = iter((10, 20, 31, 42, 3671, 3675, 3680))
    monkeypatch.setattr(progress_module, "perf_counter", lambda: next(times))
    batches = training_batches(2)
    validation = [replace(batches[0], targets=batches[0].targets / 2)]
    outputs, _, _ = observe_training(monkeypatch)
    training = TrainingConfig(
        epochs=2, chunk_length=1000, log_every_sequences=1, loss={"name": "mse"}
    )

    # Act
    model = gru_module.GRUModel(hidden_size=2, num_layers=1).fit(
        batches, val_data=validation, training=training
    )
    lines = log_output.getvalue().splitlines()
    # Assert
    assert [fields(line)["elapsed"] for line in lines] == [
        "00:00:10",
        "00:00:21",
        "00:00:32",
        "01:01:01",
        "01:01:05",
        "01:01:10",
    ]
    intervals = [fields(line) for line in lines if "epoch_end" not in line]
    assert [(line["epoch"], line["seq"]) for line in intervals] == [
        ("1/2", "1"),
        ("1/2", "2"),
        ("2/2", "1"),
        ("2/2", "2"),
    ]
    predictions = np.concatenate(outputs).reshape(2, 2, 20_000, 2)
    summaries = [fields(line) for line in lines if "epoch_end" in line]
    assert len(summaries) == 2
    for epoch, actual in enumerate(summaries):
        assert_metrics(actual, batches, predictions[epoch], prefix="train_")
        report = model.history[epoch].validation
        assert float(actual["valid_wp_t0"]) == pytest.approx(report["t0"], abs=1e-6)
        assert float(actual["valid_wp_t1"]) == pytest.approx(report["t1"], abs=1e-6)
        assert float(actual["valid_weighted_pearson"]) == pytest.approx(
            report["weighted_pearson"], abs=1e-6
        )
    assert int(summaries[-1]["best_epoch"]) == model.selected_epoch


def test_disabling_progress_is_silent_and_preserves_training(log_output):
    # Arrange
    batches = training_batches(1)
    enabled = gru_module.GRUModel(hidden_size=2, num_layers=1).fit(
        batches, training=TrainingConfig(chunk_length=1000)
    )
    assert log_output.getvalue()
    log_output.seek(0)
    log_output.truncate()
    # Act
    disabled = gru_module.GRUModel(hidden_size=2, num_layers=1).fit(
        batches, training=TrainingConfig(chunk_length=1000, log_every_sequences=0)
    )
    # Assert
    assert log_output.getvalue() == ""
    assert enabled.history == disabled.history
    for name, weights in enabled.network.state_dict().items():
        torch.testing.assert_close(weights, disabled.network.state_dict()[name], rtol=0, atol=0)


def test_training_scores_preserve_float_predictions_with_integer_targets(monkeypatch, log_output):
    # Arrange
    batch = training_batches(1)[0]
    batch = replace(batch, targets=np.rint(batch.targets).astype(np.int64))
    outputs, _, _ = observe_training(monkeypatch)

    # Act
    gru_module.GRUModel(hidden_size=2, num_layers=1).fit(
        [batch], training=TrainingConfig(chunk_length=1000, loss={"name": "mse"})
    )
    interval = fields(log_output.getvalue().splitlines()[0])
    predictions = [np.concatenate(outputs)]
    # Assert
    assert_metrics(interval, [batch], predictions)


@pytest.mark.parametrize("value", [-1, True, 1.5, "5", None])
def test_logging_interval_rejects_invalid_values(value):
    with pytest.raises(ValueError, match="log_every_sequences"):
        TrainingConfig(log_every_sequences=value)


def test_statistics_format_all_skipped_updates_and_legacy_state():
    # Arrange
    from hft.models.progress import TrainingStatistics

    legacy = TrainingStatistics().to_state()
    for name in (
        "attempts",
        "skipped_updates",
        "skip_reasons",
        "state_resets",
        "events",
        "dropped_events",
    ):
        legacy.pop(name, None)
    statistics = TrainingStatistics.from_state(legacy)

    # Act
    statistics.add_skip("nonfinite_prediction", {"attempt": 1}, state_reset=True)
    rendered = statistics.format()
    restored = TrainingStatistics.from_state(statistics.to_state())

    # Assert
    assert restored.attempts == 1
    assert restored.updates == 0
    assert restored.skipped_updates == 1
    assert restored.skip_reasons == {"nonfinite_prediction": 1}
    assert restored.state_resets == 1
    assert "loss=null" in rendered
    assert "weighted_pearson=null" in rendered
    assert "clipped=0.0%" in rendered


def test_statistics_bounds_event_details_without_losing_counters():
    # Arrange
    from hft.models.progress import TrainingStatistics

    statistics = TrainingStatistics()

    # Act
    for index in range(1003):
        statistics.add_skip("gradient", {"attempt": index})
    restored = TrainingStatistics.from_state(statistics.to_state())

    # Assert
    assert restored.attempts == restored.skipped_updates == 1003
    assert restored.skip_reasons == {"gradient": 1003}
    assert len(restored.events) == 1000
    assert restored.events[0] == {"attempt": 3}
    assert restored.events[-1] == {"attempt": 1002}
    assert restored.dropped_events == 3


@pytest.mark.parametrize("explicit_mask", [False, True])
def test_progress_excludes_failed_prediction_rows(explicit_mask):
    # Arrange
    from types import SimpleNamespace

    from hft.models.progress import TrainingProgress, TrainingStatistics

    batch = training_batches(1)[0]
    prediction = batch.targets.copy()
    prediction[100:120] = float("nan")
    mask = batch.need_prediction.copy()
    mask[100:130] = False
    result = SimpleNamespace(predictions=(prediction,), statistics=TrainingStatistics())
    if explicit_mask:
        result.prediction_masks = (mask,)
    tracker = TrainingProgress(TrainingConfig(log_every_sequences=0), emit=False)
    tracker.start_epoch(1)

    # Act
    tracker.add_batch([batch], result)
    restored = TrainingStatistics.from_state(tracker.total.to_state())

    # Assert
    assert restored.metric.blocks_seen == 1
    assert restored.metric.selected_rows == 19901 - (30 if explicit_mask else 20)
    assert restored.metric.result()["weighted_pearson"] == pytest.approx(1.0)


def test_progress_merges_skip_counters_and_flushes_an_all_skipped_window():
    # Arrange
    from types import SimpleNamespace

    from hft.models.progress import TrainingProgress, TrainingStatistics

    batch = training_batches(1)[0]
    statistics = TrainingStatistics()
    statistics.add_skip("state", {"attempt": 1}, state_reset=True)
    result = SimpleNamespace(
        predictions=(np.full_like(batch.targets, float("nan")),), statistics=statistics
    )
    tracker = TrainingProgress(TrainingConfig(log_every_sequences=1), emit=False)
    tracker.start_epoch(1)

    # Act
    tracker.add_batch([batch], result)

    # Assert
    assert tracker.total.skipped_updates == 1
    assert tracker.total.state_resets == 1
    assert tracker.total.metric.blocks_seen == 1
    assert tracker.total.metric.selected_rows == 0
    assert tracker.window.skipped_updates == 0
    assert tracker.window.metric.blocks_seen == 0


@pytest.mark.parametrize(
    "field,value",
    [
        ("unexpected", 1),
        ("attempts", 2),
        ("skip_reasons", {"state": 2}),
        ("state_resets", 2),
        ("events", [{"value": float("nan")}]),
    ],
)
def test_statistics_rejects_inconsistent_extended_state(field, value):
    # Arrange
    from hft.models.progress import TrainingStatistics

    statistics = TrainingStatistics()
    statistics.add_skip("state")
    payload = statistics.to_state()
    payload[field] = value

    # Act / Assert
    with pytest.raises(ValueError):
        TrainingStatistics.from_state(payload)
