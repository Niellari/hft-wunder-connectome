import dataclasses
import os
import random
from functools import cache

import numpy as np
import pytest
import test_training_monitoring as monitoring_tests
import torch
from test_checkpoints import read_metadata

from hft.data import datasets
from hft.evaluation import evaluator
from hft.models import gru


def assert_payload_equal(actual, expected):
    if isinstance(expected, torch.Tensor):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            assert_payload_equal(actual[key], expected[key])
    elif isinstance(expected, (list, tuple)):
        assert len(actual) == len(expected)
        for left, right in zip(actual, expected, strict=True):
            assert_payload_equal(left, right)
    else:
        assert actual == expected


@cache
def random_model_type():
    class RandomModel(monitoring_tests.full_batch_model_type()):
        model_kind = "test_epoch_rng"

        def __init__(self):
            super().__init__()
            self.network.register_forward_pre_hook(
                lambda module, args: (
                    torch.nn.functional.dropout(args[0], p=0.2, training=module.training),
                )
            )

        def fit_batch(self, batches, **kwargs):
            with torch.no_grad():
                self.network.bias.add_(float(random.random() + np.random.random()) * 0.001)
            return super().fit_batch(batches, **kwargs)

    return RandomModel


@pytest.mark.parametrize("stochastic", [False, True])
def test_epoch_resume_matches_uninterrupted_adamw(write_sequences, tmp_path, stochastic):
    # Arrange
    from hft.models import TrainingConfig, load_model
    from hft.utils import FEATURE_COLUMNS

    columns = FEATURE_COLUMNS if stochastic else FEATURE_COLUMNS[:3]
    train = datasets.SequenceDataset(
        write_sequences("train.parquet", ids=(11,)), feature_columns=columns
    )
    valid = datasets.SequenceDataset(
        write_sequences("valid.parquet", ids=(22,)), feature_columns=columns
    )
    config = TrainingConfig(epochs=2, chunk_length=5000, batch_size=1, log_every_sequences=0)
    make_model = (
        random_model_type()
        if stochastic
        else lambda: gru.GRUModel(input_size=3, hidden_size=2, num_layers=1)
    )
    random.seed(381)
    np.random.seed(714)
    continuous = make_model().fit(
        train, val_data=valid, training=config, checkpoint_dir=tmp_path / "continuous"
    )
    random.seed(381)
    np.random.seed(714)
    make_model().fit(
        train,
        val_data=valid,
        training=dataclasses.replace(config, epochs=1),
        checkpoint_dir=tmp_path / "first",
    )

    # Act
    resumed = load_model(tmp_path / "first/batch-0000000001")
    random.random()
    np.random.random(13)
    torch.rand(17)
    resumed.fit(train, val_data=valid, training=config, checkpoint_dir=tmp_path / "resumed")
    actual = torch.load(tmp_path / "resumed/batch-0000000002/weights.pt", weights_only=True)
    expected = torch.load(tmp_path / "continuous/batch-0000000002/weights.pt", weights_only=True)

    # Assert
    assert read_metadata(tmp_path / "first/batch-0000000001")["format_version"] == 4
    assert_payload_equal(actual, expected)
    assert resumed.selected_epoch == continuous.selected_epoch
    assert_payload_equal(resumed.network.state_dict(), continuous.network.state_dict())
    assert [r.training_mse for r in resumed.history] == [r.training_mse for r in continuous.history]
    assert [r.optimizer_steps for r in resumed.history] == [
        r.optimizer_steps for r in continuous.history
    ]
    assert [r.validation["weighted_pearson"] for r in resumed.history] == [
        r.validation["weighted_pearson"] for r in continuous.history
    ]
    resumed.save(tmp_path / "inference")
    assert read_metadata(tmp_path / "inference")["format_version"] == 4
    assert set(torch.load(tmp_path / "inference/weights.pt", weights_only=True)) == {"current"}


def test_legacy_epoch_checkpoint_warns_and_keeps_fresh_optimizer(write_sequences, tmp_path, caplog):
    # Arrange
    from test_checkpoints import checkpoint_parts, completed_state

    from hft.models import TrainingConfig, artifacts

    data, model, state = checkpoint_parts(write_sequences)
    state = completed_state(data, state)
    artifacts.save_model(
        model, tmp_path / "legacy", training_state=state, best_weights=model.network.state_dict()
    )
    loaded = artifacts.load_model(tmp_path / "legacy")

    # Act
    with caplog.at_level("WARNING", logger="hft.models.training"):
        loaded.fit(
            data,
            val_data=data,
            training=TrainingConfig(epochs=2, chunk_length=10000),
            checkpoint_dir=tmp_path / "new",
        )

    # Assert
    assert "fresh AdamW" in caplog.text
    assert loaded.history[-1].epoch == 2
    assert read_metadata(tmp_path / "new/batch-0000000002")["format_version"] == 4


def test_invalid_epoch_payload_prevents_updates(write_sequences, tmp_path):
    # Arrange
    from test_checkpoints import epoch_checkpoint_parts

    from hft.models import TrainingConfig, artifacts

    model, state, _, payload = epoch_checkpoint_parts(write_sequences)
    artifacts.save_model(
        model,
        tmp_path / "checkpoint",
        training_state=state,
        best_weights=model.network.state_dict(),
        resume_payload=payload,
    )
    loaded = artifacts.load_model(tmp_path / "checkpoint")
    loaded._resume_payload["optimizer"]["param_groups"][0]["lr"] = 0.5
    data = datasets.SequenceDataset(state.train_source["path"])
    before = {name: value.clone() for name, value in loaded.network.state_dict().items()}

    # Act / Assert
    with pytest.raises(ValueError, match="optimizer"):
        loaded.fit(
            data,
            val_data=data,
            training=TrainingConfig(epochs=2, chunk_length=10000),
            checkpoint_dir=tmp_path / "new",
        )
    assert_payload_equal(loaded.network.state_dict(), before)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("origin,target", [("cuda", "cuda"), ("cuda", "cpu"), ("cpu", "cuda")])
def test_epoch_resume_cuda_devices(write_sequences, tmp_path, monkeypatch, origin, target):
    # Arrange
    from hft.models import TrainingConfig, load_model
    from hft.utils import FEATURE_COLUMNS

    data = datasets.SequenceDataset(write_sequences(ids=(11,)), feature_columns=FEATURE_COLUMNS[:3])
    config = TrainingConfig(chunk_length=1000, log_every_sequences=0, device=origin)
    gru.GRUModel(input_size=3, hidden_size=2, num_layers=1).fit(
        data, val_data=data, training=config, checkpoint_dir=tmp_path / "first"
    )
    loaded = load_model(tmp_path / "first/batch-0000000001")
    expected = loaded._resume_payload["optimizer"]["state"]
    before_steps = []
    step = torch.optim.AdamW.step

    def observed_step(optimizer, *args, **kwargs):
        if not before_steps:
            actual = optimizer.state_dict()["state"]
            assert_payload_equal(
                {i: {k: v.cpu() for k, v in s.items()} for i, s in actual.items()}, expected
            )
            for parameter, state in optimizer.state.items():
                assert state["exp_avg"].device == parameter.device
                assert state["step"].device.type == "cpu"
            before_steps.append(True)
        return step(optimizer, *args, **kwargs)

    monkeypatch.setattr(torch.optim.AdamW, "step", observed_step)

    # Act
    if origin != target:
        with pytest.warns(RuntimeWarning, match="device changed"):
            loaded.fit(
                data,
                val_data=data,
                training=dataclasses.replace(config, epochs=2, device=target),
                checkpoint_dir=tmp_path / "next",
            )
    else:
        loaded.fit(
            data,
            val_data=data,
            training=dataclasses.replace(config, epochs=2),
            checkpoint_dir=tmp_path / "next",
        )

    # Assert
    assert before_steps == [True]
    assert loaded.history[-1].epoch == 2
    assert all(torch.isfinite(p).all() for p in loaded.network.parameters())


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
    assert model.history[-1].training_mse == pytest.approx(totals["mse_total"] / totals["elements"])
    assert model.history[-1].training_loss == pytest.approx(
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
