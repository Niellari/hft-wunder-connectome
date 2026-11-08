import dataclasses
import os

import pytest
import test_training_monitoring as monitoring_tests
import torch
from test_checkpoints import read_metadata

from hft.data import datasets
from hft.evaluation import evaluator
from hft.models import gru


class InterruptedTraining(RuntimeError):
    pass


def test_group_checkpoint_resume(write_sequences, tmp_path):
    # Arrange
    from hft.models.training import TrainingConfig
    from hft.utils import FEATURE_COLUMNS

    data = datasets.SequenceDataset(
        write_sequences(ids=(11, 22, 33, 44, 55)), feature_columns=FEATURE_COLUMNS[:3]
    )
    config = TrainingConfig(
        batch_size=2, chunk_length=10000, validation_every_batches=3, validation_sample_batches=1
    )
    gru.GRUModel(hidden_size=1, num_layers=1, input_size=3).fit(
        data, val_data=data, training=config, checkpoint_dir=tmp_path / "initial"
    )
    loaded = gru.GRUModel.load(tmp_path / "initial/batch-0000000003")
    state = loaded._resume_state

    # Act
    loaded.fit(data, val_data=data, training=config, checkpoint_dir=tmp_path / "continued")
    final = gru.GRUModel.load(tmp_path / "continued/batch-0000000005")

    # Assert
    assert state.next_batch_index == 3
    assert state.optimizer_steps == 4
    assert state.progress_state["window"]["metric"]["blocks_seen"] == 3
    assert state.progress_state["next_log_batch"] == 5
    assert final._resume_state.optimizer_steps == 6
    assert final._resume_state.train_batches_seen == 5
    assert final._resume_state.validation_seq_ids == state.validation_seq_ids
    assert [item["train_batches_seen"] for item in loaded.validation_history] == [0, 3]
    changed = gru.GRUModel.load(tmp_path / "initial/batch-0000000003")
    with pytest.raises(ValueError, match="batch_size"):
        changed.fit(
            data,
            val_data=data,
            training=dataclasses.replace(config, batch_size=1),
            checkpoint_dir=tmp_path / "incompatible",
        )


def interrupted_run(write_sequences, tmp_path, monkeypatch, *, stop=1, **settings):
    train = datasets.SequenceDataset(write_sequences("train.parquet", ids=(11, 22, 33)))
    valid = datasets.SequenceDataset(write_sequences("valid.parquet", ids=(44,)))
    config = monitoring_tests.monitoring_config(**settings)
    root = tmp_path / "original"
    save = gru.GRUModel._save_checkpoint

    def save_then_stop(self, path, state, **kwargs):
        save(self, path, state, **kwargs)
        if state.train_batches_seen == stop:
            raise InterruptedTraining("simulated stop after completed checkpoint")

    with monkeypatch.context() as patch:
        patch.setattr(gru.GRUModel, "_save_checkpoint", save_then_stop)
        with pytest.raises(InterruptedTraining):
            gru.GRUModel(hidden_size=2, num_layers=1).fit(
                train, val_data=valid, training=config, checkpoint_dir=root
            )
    return train, valid, config, root / f"batch-{stop:010d}"


def test_resume_keeps_loaded_weights_and_restores_adamw(write_sequences, tmp_path, monkeypatch):
    # Arrange
    train, valid, config, path = interrupted_run(write_sequences, tmp_path, monkeypatch)
    model = gru.GRUModel.load(path)
    expected = {k: v.clone() for k, v in model.network.state_dict().items()}
    first_weights, optimizer_states, ids, first_hidden = [], [], [], []
    forward = gru.GRUNetwork.forward
    step = torch.optim.AdamW.step
    read = datasets.SequenceDataset.iter_from

    def observed_forward(network, features, hidden):
        if network.training and torch.is_grad_enabled() and not first_weights:
            first_weights.append({k: v.clone() for k, v in network.state_dict().items()})
            first_hidden.append(int(torch.count_nonzero(hidden)))
        return forward(network, features, hidden)

    def observed_step(optimizer, *args, **kwargs):
        optimizer_states.append(len(optimizer.state))
        return step(optimizer, *args, **kwargs)

    def observed_read(source, start):
        for batch in read(source, start):
            if source.path == train.path:
                ids.append(batch.seq_ix)
            yield batch

    def forbid_sample(*args, **kwargs):
        raise AssertionError("resume must select the saved validation IDs")

    monkeypatch.setattr(gru.GRUNetwork, "forward", observed_forward)
    monkeypatch.setattr(torch.optim.AdamW, "step", observed_step)
    monkeypatch.setattr(datasets.SequenceDataset, "iter_from", observed_read)
    monkeypatch.setattr(datasets.SequenceDataset, "sample", forbid_sample)

    # Act
    model.fit(train, val_data=valid, training=config, checkpoint_dir=tmp_path / "continued")

    # Assert
    assert ids == [22, 33]
    assert optimizer_states[0] == len(model.network.state_dict())
    assert first_hidden == [0]
    for key, value in expected.items():
        torch.testing.assert_close(first_weights[0][key], value, rtol=0, atol=0)
    assert sum(r["train_batches_seen"] == 0 for r in model.validation_history) == 1
    assert [r["validation_seq_ids"] for r in model.validation_history] == [[44]] * 4


@pytest.mark.parametrize("stop", [0, 2, 3])
def test_resume_zero_mid_and_epoch_end(write_sequences, tmp_path, monkeypatch, stop):
    # Arrange
    train, valid, config, path = interrupted_run(
        write_sequences, tmp_path, monkeypatch, stop=stop, epochs=2
    )
    model = gru.GRUModel.load(path)

    # Act
    model.fit(train, val_data=valid, training=config, checkpoint_dir=tmp_path / "continued")
    final = read_metadata(tmp_path / "continued/batch-0000000006")["training_state"]

    # Assert
    assert len(model.history) == 2
    assert final["train_batches_seen"] == 6
    assert final["optimizer_steps"] == 12
    assert [r["train_batches_seen"] for r in model.validation_history] == list(range(7))


@pytest.mark.parametrize("fault", ["file", "limit", "config", "architecture", "output"])
def test_resume_rejects_changed_sources_before_updates(
    write_sequences, tmp_path, monkeypatch, fault
):
    # Arrange
    train, valid, config, path = interrupted_run(write_sequences, tmp_path, monkeypatch, stop=0)
    model = gru.GRUModel.load(path)
    before = {k: v.clone() for k, v in model.network.state_dict().items()}
    root = tmp_path / "continued"
    if fault == "file":
        stat = valid.path.stat()
        os.utime(valid.path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
    elif fault == "limit":
        train = datasets.SequenceDataset(train.path, max_sequences=2)
    elif fault == "config":
        config = dataclasses.replace(config, chunk_length=512)
    elif fault == "architecture":
        model.architecture["dropout"] = 0.2
    else:
        root = path.parent

    # Act / Assert
    with pytest.raises((ValueError, FileExistsError)):
        model.fit(train, val_data=valid, training=config, checkpoint_dir=root)
    for key, value in before.items():
        torch.testing.assert_close(model.network.state_dict()[key], value, rtol=0, atol=0)


@pytest.mark.parametrize("logging", [0, 5])
def test_resume_restores_partial_epoch_statistics(write_sequences, tmp_path, monkeypatch, logging):
    # Arrange
    train, valid, config, path = interrupted_run(
        write_sequences, tmp_path, monkeypatch, stop=2, log_every_sequences=logging
    )
    old = read_metadata(path)["training_state"]
    model = gru.GRUModel.load(path)

    # Act
    model.fit(train, val_data=valid, training=config, checkpoint_dir=tmp_path / "continued")
    final = read_metadata(tmp_path / "continued/batch-0000000003")["training_state"]
    totals = final["progress_state"]["total"]

    # Assert
    assert old["progress_state"]["total"]["metric"]["blocks_seen"] == 2
    assert totals["metric"]["blocks_seen"] == 3
    assert totals["elements"] == 3 * 39802
    assert totals["metric"]["selected_rows"] == 3 * 19901
    assert model.history[-1].training_mse == pytest.approx(
        totals["loss_total"] / totals["elements"]
    )


def test_resume_preserves_prior_best_epoch(write_sequences, tmp_path, monkeypatch):
    # Arrange
    evaluate = evaluator.evaluate_validation

    def controlled_scores(self, data, **kwargs):
        report = evaluate(self, data, **kwargs)
        score = 0.9 if kwargs["scope"] == "mini" else (0.5 if kwargs["epoch"] == 1 else 0.1)
        report.update(t0=score, t1=score, weighted_pearson=score)
        return report

    monkeypatch.setattr(evaluator, "evaluate_validation", controlled_scores)
    train, valid, config, path = interrupted_run(
        write_sequences, tmp_path, monkeypatch, stop=3, epochs=2
    )
    model = gru.GRUModel.load(path)
    best = {k: v.clone() for k, v in model._resume_best_weights.items()}

    # Act
    model.fit(train, val_data=valid, training=config, checkpoint_dir=tmp_path / "continued")
    current = gru.GRUModel.load(tmp_path / "continued/batch-0000000006")

    # Assert
    assert model.selected_epoch == 1
    for key, value in best.items():
        torch.testing.assert_close(model.network.state_dict()[key], value, rtol=0, atol=0)
    assert any(
        not torch.equal(value, current.network.state_dict()[key]) for key, value in best.items()
    )


def test_completed_checkpoint_requires_more_total_epochs(write_sequences, tmp_path, monkeypatch):
    # Arrange
    train, valid, config, path = interrupted_run(write_sequences, tmp_path, monkeypatch, stop=3)
    model = gru.GRUModel.load(path)

    # Act / Assert
    with pytest.raises(ValueError, match="epochs"):
        model.fit(train, val_data=valid, training=config, checkpoint_dir=tmp_path / "continued")
