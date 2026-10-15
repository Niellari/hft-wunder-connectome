import json

import numpy as np
import pytest
import torch

from hft.data import datasets
from hft.evaluation import evaluator
from hft.models import gru, training


def monitoring_config(**changes):
    values = dict(
        epochs=1,
        chunk_length=10000,
        log_every_sequences=0,
        validation_every_batches=1,
        validation_sample_batches=1,
    )
    values.update(changes)
    return training.TrainingConfig(**values)


def test_exact_default_schedule():
    # Arrange
    config = monitoring_config(validation_every_batches=1000)

    # Act
    positions = [
        n for n in range(2001) if gru.GRUModel._mini_validation_due(config, n, initial=(n == 0))
    ]

    # Assert
    assert positions == [0, 1000, 2000]
    assert 100 not in positions
    assert 200 not in positions


def test_zero_validation_before_first_update(write_sequences, tmp_path, monkeypatch, capsys):
    # Arrange
    train = datasets.SequenceDataset(write_sequences("train.parquet", ids=(11,)))
    valid = datasets.SequenceDataset(write_sequences("valid.parquet", ids=(22,)))
    events = []
    save = gru.GRUModel._save_checkpoint
    step = torch.optim.AdamW.step

    def observed_save(self, path, state, **kwargs):
        events.append(("save", state.train_batches_seen))
        return save(self, path, state, **kwargs)

    def observed_step(self, *args, **kwargs):
        events.append(("update", None))
        return step(self, *args, **kwargs)

    monkeypatch.setattr(gru.GRUModel, "_save_checkpoint", observed_save)
    monkeypatch.setattr(torch.optim.AdamW, "step", observed_step)

    # Act
    model = gru.GRUModel(hidden_size=2, num_layers=1).fit(
        train,
        val_data=valid,
        training=monitoring_config(),
        checkpoint_dir=tmp_path / "run",
    )
    initial = gru.GRUModel.load(tmp_path / "run/batch-0000000000")

    # Assert
    assert events[0] == ("save", 0)
    assert [r["train_batches_seen"] for r in model.validation_history] == [0, 1]
    assert initial._resume_state.optimizer_steps == 0
    assert "validation" in capsys.readouterr().out
    assert initial.selected_epoch is None


def test_cadence_counts_batches_across_epochs(write_sequences, tmp_path):
    # Arrange
    train = datasets.SequenceDataset(write_sequences("train.parquet", ids=(11, 22, 33)))
    valid = datasets.SequenceDataset(write_sequences("valid.parquet", ids=(44,)))
    root = tmp_path / "run"

    # Act
    model = gru.GRUModel(hidden_size=2, num_layers=1).fit(
        train,
        val_data=valid,
        training=monitoring_config(epochs=2, validation_every_batches=2),
        checkpoint_dir=root,
    )
    final_state = json.loads((root / "batch-0000000006/training_state.json").read_text())

    # Assert
    assert [r["train_batches_seen"] for r in model.validation_history] == [0, 2, 4, 6]
    assert sorted(p.name for p in root.iterdir()) == [
        "batch-0000000000",
        "batch-0000000002",
        "batch-0000000003",
        "batch-0000000004",
        "batch-0000000006",
    ]
    assert final_state["optimizer_steps"] == 12
    assert final_state["next_epoch"] == 3
    assert final_state["next_batch_index"] == 0
    assert len(final_state["history"]) == 2


def test_epoch_boundary_publishes_once(write_sequences, tmp_path):
    # Arrange
    data = datasets.SequenceDataset(write_sequences(ids=(11,)), max_sequences=1)
    root = tmp_path / "run"

    # Act
    gru.GRUModel(hidden_size=2, num_layers=1).fit(
        data, val_data=data, training=monitoring_config(), checkpoint_dir=root
    )
    path = root / "batch-0000000001"
    full = json.loads((path / "full_validation.json").read_text())
    mini = json.loads((path / "validation.json").read_text())

    # Assert
    assert len(list(root.iterdir())) == 2
    assert full["scope"] == "limited"
    assert full["max_sequences"] == 1
    assert mini["scope"] == "mini"
    assert mini["validation_seq_ids"] == [11]


def test_monitoring_preserves_training_state(write_sequences, tmp_path):
    # Arrange
    data = datasets.SequenceDataset(write_sequences(ids=(11,)))
    model = gru.GRUModel(hidden_size=2, num_layers=1)
    model.network.train()
    before = {k: v.clone() for k, v in model.network.state_dict().items()}
    torch_state = torch.random.get_rng_state().clone()
    numpy_state = np.random.get_state()

    # Act
    report = model._evaluate_validation(
        data, epoch=1, train_batches_seen=0, artifact=tmp_path / "snapshot", scope="mini"
    )
    rng_after_evaluation = torch.random.get_rng_state().clone()
    numpy_after_evaluation = np.random.get_state()
    snapshot = gru.GRUModel(hidden_size=2, num_layers=1)
    snapshot.network.load_state_dict(before)
    snapshot.fitted = True
    expected = evaluator.evaluate(snapshot, data, split="valid")

    # Assert
    for key, value in before.items():
        torch.testing.assert_close(model.network.state_dict()[key], value)
    assert model.network.training
    assert not model.fitted
    assert report["selected_rows"] == 6634
    for metric in ("t0", "t1", "weighted_pearson"):
        assert report[metric] == pytest.approx(expected[metric])
    np.testing.assert_array_equal(numpy_state[1], numpy_after_evaluation[1])
    assert numpy_state[2:] == numpy_after_evaluation[2:]
    torch.testing.assert_close(torch_state, rng_after_evaluation, rtol=0, atol=0)


def test_invalid_monitor_mask_fails_before_update(write_sequences, tmp_path, monkeypatch):
    # Arrange
    train = datasets.SequenceDataset(write_sequences("train.parquet", ids=(11,)))
    valid = datasets.SequenceDataset(write_sequences("valid.parquet", ids=(22,), scored=False))
    updates = []
    monkeypatch.setattr(torch.optim.AdamW, "step", lambda *args, **kwargs: updates.append(1))

    # Act / Assert
    with pytest.raises(ValueError, match="is_scored"):
        gru.GRUModel(hidden_size=2, num_layers=1).fit(
            train, val_data=valid, training=monitoring_config(), checkpoint_dir=tmp_path / "run"
        )
    assert updates == []


def test_mini_validation_ignores_epoch_debug_limit(write_sequences, tmp_path):
    # Arrange
    train = datasets.SequenceDataset(write_sequences("train.parquet", ids=(11,)))
    valid = datasets.SequenceDataset(
        write_sequences("valid.parquet", ids=(22, 33, 44)), max_sequences=1
    )

    # Act
    model = gru.GRUModel(hidden_size=2, num_layers=1).fit(
        train,
        val_data=valid,
        training=monitoring_config(validation_sample_batches=2),
        checkpoint_dir=tmp_path / "run",
    )

    # Assert
    assert len(model.validation_history[0]["validation_seq_ids"]) == 2
    assert model.validation_history[0]["selected_rows"] == 2 * 6634
    assert valid.sequence_ids == (22,)
    assert model.history[-1].validation["scope"] == "limited"


@pytest.mark.parametrize("interval", [1, 2])
def test_epoch_validation_prints_with_train_logging_disabled(
    write_sequences, tmp_path, capsys, interval
):
    # Arrange
    data = datasets.SequenceDataset(write_sequences(ids=(11,)))

    # Act
    gru.GRUModel(hidden_size=2, num_layers=1).fit(
        data,
        val_data=data,
        training=monitoring_config(validation_every_batches=interval),
        checkpoint_dir=tmp_path / "run",
    )
    output = capsys.readouterr().out

    # Assert
    assert "validation scope=full epoch=1 train_batches=1" in output
    assert "weighted_pearson=" in output
    assert "duration=" in output
