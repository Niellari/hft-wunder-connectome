from copy import deepcopy
from functools import cache

import numpy as np
import pytest
import torch
from test_checkpoints import read_metadata

from hft.data import datasets
from hft.evaluation import evaluator
from hft.models import gru, training


@cache
def full_batch_model_type():
    """Exercises a recipe whose update count does not depend on recurrent chunks."""
    from random import random

    from hft.models.base import BasePredictor, PyTorchModel
    from hft.models.progress import TrainingStatistics

    class Predictor(BasePredictor):
        def __init__(self, network):
            self.network = torch.nn.Linear(112, 2)
            self.network.load_state_dict(network.state_dict())
            self.network.eval()
            # A constructor may consume RNG before replacing initialized weights.
            np.random.random()
            random()

        def reset(self):
            pass

        def predict_step(self, features):
            with torch.inference_mode():
                return self.network(torch.from_numpy(features.copy())).numpy()

    class FullBatchModel(PyTorchModel):
        model_kind = "test_full_batch"

        def __init__(self):
            super().__init__(torch.nn.Linear(112, 2), {})

        def create_predictor(self):
            return Predictor(self.network)

        def fit_batch(self, batches, *, optimizer, training, collect_predictions=True, epoch=0):
            features = torch.from_numpy(np.stack([batch.features for batch in batches]))
            targets = torch.from_numpy(np.stack([batch.targets for batch in batches]))
            selected = torch.from_numpy(np.stack([batch.need_prediction for batch in batches]))
            output = self.network(features)
            loss = (output[selected] - targets[selected]).square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm = training_module._clip_grad_norm_float64_(
                self.network.parameters(), training.gradient_clip
            )
            optimizer.step()
            stats = TrainingStatistics()
            stats.add_step(
                float(loss.detach()), int(selected.sum()) * 2, float(norm), training.gradient_clip
            )
            return training_module.BatchTrainingResult(
                tuple(output.detach().numpy().copy()) if collect_predictions else None, stats
            )

    from hft.models import training as training_module

    return FullBatchModel


@cache
def lstm_model_type():
    """Provides a second model type without adding a product LSTM module."""
    from hft.models.base import BasePredictor, PyTorchModel

    class Network(torch.nn.Module):
        def __init__(self, hidden_size):
            super().__init__()
            self.lstm = torch.nn.LSTM(112, hidden_size, batch_first=True)
            self.head = torch.nn.Linear(hidden_size, 2)

        def initial_state(self, batch_size):
            zeros = next(self.parameters()).new_zeros(1, batch_size, self.lstm.hidden_size)
            return zeros, zeros.clone()

        def detach_state(self, state):
            return tuple(value.detach() for value in state)

        def forward(self, features, state):
            output, state = self.lstm(features, state)
            return self.head(output), state

    class Predictor(BasePredictor):
        def __init__(self, network):
            self.network = deepcopy(network).cpu().eval()
            self.reset()

        def reset(self):
            zeros = torch.zeros(1, 1, self.network.lstm.hidden_size)
            self.state = (zeros, zeros.clone())

        def predict_step(self, features):
            with torch.inference_mode():
                output, self.state = self.network(
                    torch.from_numpy(features.copy()).reshape(1, 1, 112), self.state
                )
            return output[0, 0].numpy().copy()

    class TestLSTMModel(PyTorchModel):
        model_kind = "test_lstm"

        def __init__(self, hidden_size=2):
            super().__init__(Network(hidden_size), dict(hidden_size=hidden_size))

        def create_predictor(self):
            if not self.fitted:
                raise ValueError("fit or load first")
            return Predictor(self.network)

        def fit_batch(self, batch, *, optimizer, training, collect_predictions=True, epoch=0):
            return training_module.fit_recurrent_batch(
                self.network,
                batch,
                optimizer=optimizer,
                training=training,
                collect_predictions=collect_predictions,
                epoch=epoch,
            )

    from hft.models import training as training_module

    return TestLSTMModel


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


def test_zero_validation_before_first_update(write_sequences, tmp_path, monkeypatch, log_output):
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
    assert "validation" in log_output.getvalue()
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
    final_state = read_metadata(root / "batch-0000000006")["training_state"]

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
    full = read_metadata(path)["full_validation"]
    mini = read_metadata(path)["validation"]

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
    report = evaluator.evaluate_validation(
        model, data, epoch=1, train_batches_seen=0, artifact=tmp_path / "snapshot", scope="mini"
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
    write_sequences, tmp_path, log_output, interval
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
    output = log_output.getvalue()

    # Assert
    assert "validation scope=full epoch=1 train_batches=1" in output
    assert "weighted_pearson=" in output
    assert "duration=" in output


def test_validation_logs_without_checkpoint_or_train_output(write_sequences, log_output):
    # Arrange
    data = datasets.SequenceDataset(write_sequences(ids=(11,)))

    # Act
    model = gru.GRUModel(hidden_size=2, num_layers=1).fit(
        data, val_data=data, training=monitoring_config(validation_every_batches=0)
    )
    lines = log_output.getvalue().splitlines()

    # Assert
    assert len(lines) == 1
    assert lines[0].startswith("validation scope=full epoch=1 train_batches=1")
    assert "duration=" in lines[0]
    assert "loss=" not in lines[0]
    assert model.history[0].validation["weighted_pearson"] is not None


def test_shared_fit_reuses_non_gru_model(write_sequences):
    # Arrange
    data = datasets.SequenceDataset(write_sequences(ids=(11,)))
    model = lstm_model_type()()
    network = model.network
    config = monitoring_config(validation_every_batches=0)

    # Act
    trained = training.fit(model, data, training=config)

    # Assert
    assert trained is model
    assert model.network is network
    assert model.fitted
    assert len(model.history) == 1
    assert np.isfinite(model.history[0].training_mse)


def test_recurrent_batch_accepts_lstm_state(write_sequences):
    # Arrange
    batch = next(iter(datasets.SequenceDataset(write_sequences(ids=(11,)))))
    model = lstm_model_type()()
    config = monitoring_config(validation_every_batches=0)
    optimizer = torch.optim.AdamW(model.network.parameters())

    # Act
    result = model.fit_batch((batch,), optimizer=optimizer, training=config)

    # Assert
    assert result.statistics.updates == 2
    assert result.statistics.elements == 39802
    assert result.predictions[0].shape == (20000, 2)
    assert np.isfinite(result.predictions).all()


def test_fresh_fit_keeps_network_identity_and_seed(write_sequences):
    # Arrange
    data = datasets.SequenceDataset(write_sequences(ids=(11,)))
    model = gru.GRUModel(hidden_size=2, num_layers=1)
    network = model.network
    config = monitoring_config(validation_every_batches=0)
    model.fit(data, training=config)
    first_weights = {k: v.clone() for k, v in model.network.state_dict().items()}

    # Act
    model.fit(data, training=config)

    # Assert
    assert model.network is network
    for name, value in first_weights.items():
        torch.testing.assert_close(model.network.state_dict()[name], value, rtol=0, atol=0)


def test_validation_snapshot_is_independent(write_sequences, tmp_path):
    # Arrange
    data = datasets.SequenceDataset(write_sequences(ids=(11,)))
    model = gru.GRUModel(hidden_size=2, num_layers=1)
    before = {k: v.clone() for k, v in model.network.state_dict().items()}
    rng = torch.random.get_rng_state().clone()

    # Act
    report = evaluator.evaluate_validation(
        model, data, epoch=1, train_batches_seen=0, artifact=tmp_path / "snapshot", scope="mini"
    )

    # Assert
    assert not model.fitted
    assert model.network.training
    assert report["scope"] == "mini"
    torch.testing.assert_close(torch.random.get_rng_state(), rng, rtol=0, atol=0)
    for name, value in before.items():
        torch.testing.assert_close(model.network.state_dict()[name], value, rtol=0, atol=0)


@pytest.mark.parametrize("stop", [1, 2])
def test_custom_batch_recipe_checkpoints_and_resumes(write_sequences, tmp_path, stop):
    # Arrange
    from dataclasses import replace

    data = datasets.SequenceDataset(write_sequences(ids=(11, 22)))
    model_type = full_batch_model_type()
    config = monitoring_config()
    model_type().fit(data, val_data=data, training=config, checkpoint_dir=tmp_path / "initial")
    loaded = model_type.load(tmp_path / f"initial/batch-{stop:010d}")

    # Act
    loaded.fit(
        data,
        val_data=data,
        training=replace(config, epochs=2),
        checkpoint_dir=tmp_path / "continued",
    )
    final = model_type.load(tmp_path / "continued/batch-0000000004")

    # Assert
    assert final._resume_state.optimizer_steps == 4
    assert final._resume_state.train_batches_seen == 4
    assert [record.optimizer_steps for record in loaded.history] == [2, 4]


@pytest.mark.parametrize("fail", [False, True])
def test_validation_restores_constructor_rng_even_on_error(write_sequences, monkeypatch, fail):
    # Arrange
    import random

    data = datasets.SequenceDataset(write_sequences(ids=(11,)))
    model_type = full_batch_model_type()
    model = model_type()
    original = model_type.create_predictor

    def construct_predictor(self):
        predictor = original(self)
        if fail:
            raise RuntimeError("prediction failed after constructor")
        return predictor

    monkeypatch.setattr(model_type, "create_predictor", construct_predictor)
    torch_rng = torch.random.get_rng_state().clone()
    numpy_rng = np.random.get_state()
    python_rng = random.getstate()

    # Act
    if fail:
        with pytest.raises(RuntimeError, match="prediction failed"):
            evaluator.evaluate_validation(
                model, data, epoch=1, train_batches_seen=0, artifact=None, scope="full"
            )
    else:
        evaluator.evaluate_validation(
            model, data, epoch=1, train_batches_seen=0, artifact=None, scope="full"
        )

    # Assert
    torch.testing.assert_close(torch.random.get_rng_state(), torch_rng, rtol=0, atol=0)
    current_numpy_rng = np.random.get_state()
    assert current_numpy_rng[0] == numpy_rng[0]
    np.testing.assert_array_equal(current_numpy_rng[1], numpy_rng[1])
    assert current_numpy_rng[2:] == numpy_rng[2:]
    assert random.getstate() == python_rng
