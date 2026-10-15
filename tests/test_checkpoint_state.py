from copy import deepcopy
from dataclasses import asdict

import pytest

import hft.models.training as training_module
from hft.data.datasets import SequenceDataset
from hft.models.progress import TrainingStatistics, _TrainingProgress
from hft.models.training import TrainingConfig


def make_state(data, **changes):
    config = TrainingConfig(chunk_length=10000)
    progress = _TrainingProgress(config, emit=False)
    progress.start_epoch(1)
    values = dict(
        next_epoch=1,
        next_batch_index=0,
        next_seq_ix=data.sequence_ids[0],
        train_batches_seen=0,
        optimizer_steps=0,
        training_config=asdict(config),
        train_source=data.describe(),
        progress_state=progress.to_state(),
    )
    values.update(changes)
    return training_module.TrainingState(**values)


def test_statistics_continue_after_roundtrip(write_sequences):
    # Arrange
    batches = list(SequenceDataset(write_sequences()))
    first = TrainingStatistics()
    first.add_step(0.5, 39802, 4.0, 1.0)
    first.metric.add(batches[0].targets, batches[0].targets * 0.6, batches[0].need_prediction)

    # Act
    restored = TrainingStatistics.from_state(first.to_state())
    for stats in (first, restored):
        stats.add_step(0.25, 39802, 0.4, 1.0)
        stats.metric.add(batches[1].targets, -batches[1].targets, batches[1].need_prediction)

    # Assert
    assert restored.to_state() == first.to_state()
    assert restored.metric.result() == first.metric.result()
    assert restored.elements == 79604
    assert restored.clipped_updates == 1
    assert TrainingStatistics.from_state(TrainingStatistics().to_state()).elements == 0


def test_progress_restores_partial_log_interval(write_sequences, capsys):
    # Arrange
    batch = next(iter(SequenceDataset(write_sequences(ids=(11,)))))
    config = TrainingConfig(log_every_sequences=5)
    progress = _TrainingProgress(config, emit=False)
    progress.start_epoch(1)
    for _ in range(7):
        progress.add_step(0.5, 39802, 2.0)
        progress.add_sequence(batch, batch.targets)

    # Act
    payload = progress.to_state()
    restored = _TrainingProgress(config, emit=False)
    restored.restore_state(payload)

    # Assert
    assert restored.sequences == 7
    assert restored.total.metric.blocks_seen == 7
    assert restored.window.metric.blocks_seen == 2
    assert restored.total.elements == 7 * 39802
    assert capsys.readouterr().out == ""


def test_state_roundtrip_and_resume_compatibility(write_sequences):
    # Arrange
    data = SequenceDataset(write_sequences())
    state = make_state(data)

    # Act
    restored = training_module.TrainingState.from_dict(state.to_dict())
    training_module.check_resume_compatibility(
        state,
        training=TrainingConfig(epochs=2, chunk_length=10000, device="cuda"),
        train_source=data.describe(),
        validation_source=None,
    )

    # Assert
    assert restored == state
    for config in (
        TrainingConfig(chunk_length=512),
        TrainingConfig(chunk_length=10000, learning_rate=0.02),
    ):
        with pytest.raises(ValueError):
            training_module.check_resume_compatibility(
                state,
                training=config,
                train_source=data.describe(),
                validation_source=None,
            )
    with pytest.raises(ValueError):
        training_module.check_resume_compatibility(
            state,
            training=TrainingConfig(chunk_length=10000),
            train_source=SequenceDataset(data.path, max_sequences=1).describe(),
            validation_source=None,
        )


@pytest.mark.parametrize(
    "field,value",
    [
        ("format_version", 99),
        ("next_epoch", True),
        ("next_batch_index", 2),
        ("train_batches_seen", -1),
        ("optimizer_steps", float("inf")),
        ("next_seq_ix", 999),
        ("validation_seq_ids", [11, 11]),
        ("best_score", float("nan")),
    ],
)
def test_state_rejects_invalid_fields(write_sequences, field, value):
    # Arrange
    data = SequenceDataset(write_sequences())
    payload = make_state(data).to_dict()
    payload[field] = value

    # Act / Assert
    with pytest.raises(ValueError):
        training_module.TrainingState.from_dict(payload)


def test_statistics_rejects_nonfinite_or_malformed_moments():
    # Arrange
    payload = TrainingStatistics().to_state()
    for value in ([float("nan"), 0], [0], [-1, 0]):
        altered = deepcopy(payload)
        altered["metric"]["weight"] = value
        # Act / Assert
        with pytest.raises(ValueError):
            TrainingStatistics.from_state(altered)


@pytest.mark.parametrize(
    "changes",
    [
        {"validation_every_batches": True},
        {"validation_every_batches": -1},
        {"validation_sample_batches": 0},
        {"validation_sample_batches": False},
        {"validation_sample_seed": -1},
        {"validation_sample_seed": True},
    ],
)
def test_monitoring_config_rejects_invalid_values(changes):
    # Arrange: changes supplies one invalid parameter.

    # Act / Assert
    with pytest.raises(ValueError):
        TrainingConfig(**changes)
