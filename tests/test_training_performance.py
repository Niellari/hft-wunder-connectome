import random
from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest
import torch

from hft.data.datasets import SequenceDataset
from hft.models import training as training_module
from hft.models.gru import GRUModel
from hft.models.training import TrainingConfig


def test_deferred_statistics_flush_preserves_observation_order():
    from hft.models.progress import TrainingStatistics

    statistics = TrainingStatistics()
    observations = [
        (torch.tensor(0.5), 4, torch.tensor(2.0)),
        (torch.tensor(0.25), 8, torch.tensor(4.0)),
        (torch.tensor(0.75), 2, torch.tensor(1.0)),
    ]

    training_module._flush_deferred_statistics(statistics, observations, max_norm=3.0)

    assert statistics.loss_total == 0.5 * 4 + 0.25 * 8 + 0.75 * 2
    assert statistics.elements == 14
    assert statistics.grad_norm_max == 4.0
    assert statistics.updates == 3
    assert statistics.clipped_updates == 1


class _LinearNetwork(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.head = torch.nn.Linear(2, 2)

    def initial_state(self, batch_size):
        return self.head.weight.new_zeros(batch_size, 2)

    def detach_state(self, state):
        return state.detach()

    def clone_state(self, state):
        return state.detach().clone()

    def state_isfinite(self, state):
        return bool(torch.isfinite(state).all())

    def forward(self, features, state):
        return self.head(features), state


class _LinearModel(GRUModel):
    def __init__(self):
        super().__init__(input_size=2, hidden_size=1, num_layers=1)
        self.network = _LinearNetwork()


def _small_batches(write_sequences, count=2):
    batch = next(iter(SequenceDataset(write_sequences(ids=(11,)))))
    batch = replace(batch, features=batch.features[:, :2], feature_columns=None)
    return [replace(batch, seq_ix=index) for index in range(count)]


def test_tuning_uses_recipe_without_mutating_live_weights_rng_or_cursor(write_sequences):
    # Arrange
    batches = _small_batches(write_sequences)
    model = _LinearModel()
    model._resume_state = {"cursor": 7}
    weights = deepcopy(model.network.state_dict())
    random.seed(15)
    np.random.seed(16)
    torch.manual_seed(17)
    python_rng, numpy_rng, torch_rng = (
        random.getstate(),
        np.random.get_state(),
        torch.get_rng_state(),
    )
    assert callable(getattr(training_module, "tune_training", None))
    training = TrainingConfig(
        chunk_length=20000,
        tuning={
            "enabled": True,
            "batch_sizes": [1, 2],
            "warmup_groups": 0,
            "active_groups": 1,
            "repeats": 1,
        },
    )

    # Act
    effective, report = training_module.tune_training(model, batches, training)

    # Assert
    assert effective.batch_size in (1, 2)
    assert len(report["candidates"]) == 2
    assert all(candidate["rows_per_second"] > 0 for candidate in report["candidates"])
    assert all(candidate["optimizer_steps"] > 0 for candidate in report["candidates"])
    assert model._resume_state == {"cursor": 7}
    assert model.history == []
    for name, value in weights.items():
        torch.testing.assert_close(value, model.network.state_dict()[name], rtol=0, atol=0)
    assert random.getstate() == python_rng
    assert np.random.get_state()[0] == numpy_rng[0]
    np.testing.assert_array_equal(np.random.get_state()[1], numpy_rng[1])
    assert np.random.get_state()[2:] == numpy_rng[2:]
    torch.testing.assert_close(torch.get_rng_state(), torch_rng, rtol=0, atol=0)


def test_tuning_rejects_nonfinite_candidate_and_preserves_live_weights(write_sequences):
    # Arrange
    class NonfiniteProbe(_LinearModel):
        def fit_batch(self, batches, **kwargs):
            if len(batches) == 2:
                with torch.no_grad():
                    next(self.network.parameters()).fill_(float("nan"))
                raise ValueError("nonfinite training loss")
            return super().fit_batch(batches, **kwargs)

    batches = _small_batches(write_sequences)
    model = NonfiniteProbe()
    assert callable(getattr(training_module, "tune_training", None))
    training = TrainingConfig(
        chunk_length=20000,
        tuning={
            "enabled": True,
            "batch_sizes": [1, 2],
            "warmup_groups": 0,
            "active_groups": 1,
            "repeats": 1,
        },
    )

    # Act
    effective, report = training_module.tune_training(model, batches, training)

    # Assert
    assert effective.batch_size == 1
    assert report["candidates"][1]["status"] == "nonfinite"
    assert all(torch.isfinite(parameter).all() for parameter in model.network.parameters())


def test_tuning_propagates_unexpected_recipe_error(write_sequences):
    # Arrange
    class BrokenRecipe(_LinearModel):
        def fit_batch(self, batches, **kwargs):
            raise RuntimeError("recipe contract broken")

    assert callable(getattr(training_module, "tune_training", None))
    training = TrainingConfig(
        tuning={
            "enabled": True,
            "batch_sizes": [1],
            "warmup_groups": 0,
            "active_groups": 1,
            "repeats": 1,
        },
    )

    # Act / Assert
    with pytest.raises(RuntimeError, match="recipe contract broken"):
        training_module.tune_training(
            BrokenRecipe(),
            _small_batches(write_sequences, 1),
            training,
        )


def test_profile_runs_bounded_real_fit_recipe_and_writes_trace(write_sequences, tmp_path):
    # Arrange
    assert callable(getattr(training_module, "profile_training", None))
    model = _LinearModel()
    training = TrainingConfig(
        chunk_length=20000,
        profiling={
            "enabled": True,
            "warmup_groups": 1,
            "active_groups": 1,
            "repeats": 1,
            "trace_dir": str(tmp_path),
        },
    )
    weights = deepcopy(model.network.state_dict())

    # Act
    report = training_module.profile_training(model, _small_batches(write_sequences, 1), training)

    # Assert
    assert report["measured_groups"] == 1
    assert report["rows_per_second"] > 0
    assert report["optimizer_steps"] > 0
    assert list(tmp_path.glob("*.json"))
    for name, value in weights.items():
        torch.testing.assert_close(value, model.network.state_dict()[name], rtol=0, atol=0)


def test_prepared_prefetch_preserves_group_order_and_packs_off_main_thread(write_sequences):
    # Arrange
    from threading import get_ident

    batches = _small_batches(write_sequences, 3)
    main_thread = get_ident()
    reader_threads = []
    assert callable(getattr(training_module, "iter_prepared_training_groups", None))

    def groups():
        for batch in batches:
            reader_threads.append(get_ident())
            yield (batch,)

    # Act
    prepared = list(
        training_module.iter_prepared_training_groups(
            groups(), "cpu", pin_memory=False, prefetch_groups=2
        )
    )

    # Assert
    assert [[batch.seq_ix for batch in group] for group in prepared] == [[0], [1], [2]]
    assert all(thread != main_thread for thread in reader_threads)
    assert all(group.features.shape == (1, 20000, 2) for group in prepared)
    np.testing.assert_array_equal(prepared[0].features.numpy()[0], batches[0].features)
    assert prepared[0].selected.dtype == torch.bool


def test_prepared_prefetch_propagates_reader_failure_and_closes(write_sequences):
    # Arrange
    batch = _small_batches(write_sequences, 1)[0]
    assert callable(getattr(training_module, "iter_prepared_training_groups", None))

    def groups():
        yield (batch,)
        raise ValueError("bad Parquet batch")

    # Act / Assert
    with pytest.raises(ValueError, match="bad Parquet batch"):
        list(training_module.iter_prepared_training_groups(groups(), "cpu", prefetch_groups=2))


def test_isolated_candidate_measures_real_updates(write_sequences):
    # Arrange
    model = _LinearModel()
    data = _small_batches(write_sequences, 2)
    config = TrainingConfig(
        chunk_length=20000,
        batch_size=2,
        log_every_sequences=0,
        tuning={"warmup_groups": 0, "active_groups": 1, "repeats": 1},
    )

    # Act
    report = training_module.measure_distributed_candidate(model, data, config)

    # Assert
    assert report["rows_per_second"] > 0
    assert report["optimizer_steps"] == 1
    assert report["world_size"] == 1


def test_rank_prefetch_transfers_only_local_batches(write_sequences):
    # Arrange
    batches = _small_batches(write_sequences, 3)
    runtime = training_module.DistributedRuntime(device="cpu", rank=1, world_size=2)

    # Act
    local = training_module.iter_rank_training_groups([tuple(batches)], runtime)
    prepared = next(training_module.iter_prepared_training_groups(local, "cpu", prefetch_groups=0))

    # Assert
    assert len(prepared) == 1
    assert prepared.features.shape[0] == 1
    assert len(prepared.global_batches) == 3
    assert prepared[0].seq_ix == 1
