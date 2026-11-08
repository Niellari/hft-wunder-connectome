import json
import os
import socket
import time
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from hft.data.datasets import SequenceBatch
from hft.models import training as training_module


class _StateLinear(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.head = torch.nn.Linear(1, 2, bias=False)
        with torch.no_grad():
            self.head.weight.fill_(1.0)

    def initial_state(self, size):
        return self.head.weight.new_zeros(size, 1)

    def detach_state(self, state):
        return state.detach()

    def forward(self, features, state):
        return self.head(features), state


def test_single_runtime_keeps_group_and_owns_no_process_group():
    # Arrange
    assert getattr(training_module, "DistributedRuntime", None) is not None
    training = SimpleNamespace(strategy="single", device="cpu")

    # Act
    runtime = training_module.DistributedRuntime.from_config(training)
    local, dummy = runtime.local_group((11, 22, 33))
    runtime.close()

    # Assert
    assert local == (11, 22, 33)
    assert not dummy
    assert runtime.is_primary
    assert runtime.world_size == 1
    assert not runtime.owns_group


def test_ddp_requires_torchrun_or_existing_group(monkeypatch):
    # Arrange
    assert getattr(training_module, "DistributedRuntime", None) is not None
    for name in ("RANK", "LOCAL_RANK", "WORLD_SIZE"):
        monkeypatch.delenv(name, raising=False)

    # Act / Assert
    with pytest.raises(ValueError, match="torchrun"):
        training_module.DistributedRuntime.from_config(
            SimpleNamespace(strategy="ddp", device="cpu")
        )


def _distributed_worker(rank, rendezvous, output):
    torch.set_num_threads(1)
    os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE="2")
    Path(f"{output}.{rank}.started").write_text("entered worker")
    dist.init_process_group(
        "gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=30)
    )
    runtime = training_module.DistributedRuntime.from_config(
        SimpleNamespace(strategy="ddp", device="cpu")
    )
    network = torch.nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        network.weight.fill_(1)
    wrapped = runtime.wrap_network(network)
    optimizer = torch.optim.SGD(wrapped.parameters(), lr=0.1)
    observations = []
    for group in ((1.0, 2.0, 3.0), (4.0,)):
        local, dummy = runtime.local_group(group)
        wrapped.is_dummy = dummy
        features = torch.tensor(local).reshape(-1, 1)
        predictions = wrapped(features)
        selected = len(local) if not dummy else 0
        count = runtime.sum_tensor(torch.tensor(float(selected)))
        loss = predictions.square().sum() * (0 if dummy else runtime.world_size / count)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if not dummy:
            observations.extend(local)
    agreed = runtime.all_true(rank != 1)
    gathered = runtime.gather_objects(observations)
    rng = runtime.gather_rng({"rank": rank})
    causal = _StateLinear()
    reference = _StateLinear()
    distributed_causal = runtime.wrap_network(causal)
    config = training_module.TrainingConfig(chunk_length=20000, gradient_clip=1e6)
    causal_optimizer = torch.optim.AdamW(causal.parameters(), lr=0.001)
    reference_optimizer = torch.optim.AdamW(reference.parameters(), lr=0.001)

    def batch(value):
        steps = np.arange(20000)
        return SequenceBatch(
            int(value),
            steps,
            np.full((20000, 1), value, np.float32),
            np.zeros((20000, 2), np.float32),
            steps >= 99,
            None,
        )

    for values in ((1.0, 2.0, 3.0), (4.0,)):
        global_batches = tuple(batch(value) for value in values)
        local, dummy = runtime.local_group(global_batches)
        distributed_causal.is_dummy = dummy
        training_module.fit_recurrent_batch(
            distributed_causal, local, optimizer=causal_optimizer, training=config
        )
        training_module.fit_recurrent_batch(
            reference, global_batches, optimizer=reference_optimizer, training=config
        )
    torch.testing.assert_close(causal.head.weight, reference.head.weight, rtol=1e-5, atol=1e-7)
    distributed_causal.is_dummy = False
    before = causal.head.weight.detach().clone()

    def corrupt(module, args, result):
        output, state = result
        return output * float("nan"), state

    handle = causal.register_forward_hook(corrupt) if rank else None
    rejected = training_module.fit_recurrent_batch(
        distributed_causal, (batch(rank + 1.0),), optimizer=causal_optimizer, training=config
    )
    if handle is not None:
        handle.remove()
    assert rejected.statistics.updates == 0 and rejected.statistics.skipped_updates == 1
    torch.testing.assert_close(causal.head.weight, before, rtol=0, atol=0)
    if runtime.is_primary:
        Path(output).write_text(
            json.dumps(
                {
                    "weight": network.weight.item(),
                    "observations": gathered,
                    "bad_rank_rejected": not agreed,
                    "rng": rng,
                }
            )
        )
    runtime.barrier()
    runtime.close()
    dist.destroy_process_group()


@pytest.mark.skipif(
    os.name == "nt" or not dist.is_available() or not dist.is_gloo_available(),
    reason="two-rank Gloo requires Linux; Windows host socket error 10049",
)
def test_two_rank_global_mean_tail_and_synchronized_failure(tmp_path):
    # Arrange
    assert getattr(training_module, "DistributedRuntime", None) is not None
    output = tmp_path / "result.json"

    # Act
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    processes = mp.spawn(
        _distributed_worker, args=(f"tcp://127.0.0.1:{port}", str(output)), nprocs=2, join=False
    )
    deadline = time.monotonic() + 60
    try:
        while not processes.join(timeout=1):
            if time.monotonic() > deadline:
                pytest.fail("two-rank test exceeded 60 seconds")
    finally:
        for process in processes.processes:
            if process.is_alive():
                process.terminate()
                process.join(timeout=5)
    report = json.loads(output.read_text())

    # Assert
    # First update: 1 - .1 * 2 * (1+4+9)/3 = 1/15.
    # Tail update: (1/15) * (1 - .1 * 2 * 16) = -11/75.
    assert report["weight"] == pytest.approx(-11 / 75, abs=1e-6)
    assert report["observations"] == [[1.0, 3.0, 4.0], [2.0]]
    assert report["bad_rank_rejected"]
    assert report["rng"] == [{"rank": 0}, {"rank": 1}]
