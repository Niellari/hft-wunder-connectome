"""The Kaggle baseline example uses the shared trainer and its artifact format."""

import json

import numpy as np
import pyarrow.parquet as pq
import pytest
import torch
from participants.nikita.scripts.gru_baseline_shared import fit_and_score_heads, train_one_pass

from hft.models.gru import GRUModel


def test_shared_finetune_creates_and_reuses_artifact(write_sequences, tmp_path):
    path = write_sequences(ids=(11,))
    model = GRUModel(hidden_size=2, num_layers=1)
    model.fitted = True
    model.provenance = {"baseline_onnx_sha256": "synthetic-baseline"}
    before = model.network.head.weight.detach().clone()

    trained, first = train_one_pass(
        model,
        path,
        tmp_path / "work",
        batch_size=1,
        chunk_length=256,
        checkpoint_every_groups=1,
    )

    assert first["trained_sequences"] == 1
    assert first["reused"] is False
    assert first["history"]["training_loss"] is not None
    assert trained.resolved_config["training"]["loss"] == {"name": "weighted_mse"}
    assert "loss_name" not in json.loads((tmp_path / "work/training-inputs.json").read_text())
    assert not torch.equal(before, trained.network.head.weight)
    assert (tmp_path / "work/trained-model/weights.pt").is_file()

    loaded, second = train_one_pass(
        model,
        path,
        tmp_path / "work",
        batch_size=1,
        chunk_length=256,
        checkpoint_every_groups=1,
    )
    assert second["reused"] is True
    assert second["history"] == first["history"]
    for name, value in trained.network.state_dict().items():
        assert torch.equal(value, loaded.network.state_dict()[name])


def test_shared_finetune_selects_tail_weighted_mse(write_sequences, tmp_path):
    path = write_sequences(ids=(11,))
    model = GRUModel(hidden_size=2, num_layers=1)
    model.fitted = True
    model.provenance = {"baseline_onnx_sha256": "synthetic-baseline"}

    trained, summary = train_one_pass(
        model,
        path,
        tmp_path / "tail-work",
        batch_size=1,
        chunk_length=256,
        checkpoint_every_groups=1,
        loss_name="tail_weighted_mse",
    )

    manifest = json.loads((tmp_path / "tail-work/training-inputs.json").read_text())
    assert manifest["loss_name"] == "tail_weighted_mse"
    assert trained.resolved_config["training"]["loss"] == {"name": "tail_weighted_mse"}
    assert summary["reused"] is False


def test_head_comparison_keeps_discovery_and_verification_disjoint(write_sequences, tmp_path):
    def varying_features(columns):
        columns["i0_p0"] = np.sin(columns["step_in_seq"] / 100).astype(np.float32)

    valid = write_sequences(ids=(11, 22), change=varying_features)
    mask = tmp_path / "valid_mask.parquet"
    pq.write_table(
        pq.read_table(valid, columns=["seq_ix", "step_in_seq", "is_scored"]),
        mask,
        row_group_size=20_000,
    )
    model = GRUModel(hidden_size=2, num_layers=1)
    model.fitted = True
    model_path = tmp_path / "weights.pt"
    model_path.write_bytes(b"test identity")

    report = fit_and_score_heads(model, valid, mask, tmp_path / "work", model_path=model_path)

    assert set(report["scores"]) == {"raw", "linear", "sigmoid"}
    assert set(report["discovery_ids"]).isdisjoint(report["verification_ids"])
    assert report["discovery_rows"] > 0 and report["verification_rows"] > 0
    assert (tmp_path / "work/heads-report.json").is_file()


def test_shared_checkpoint_resumes_after_interruption(write_sequences, tmp_path, monkeypatch):
    path = write_sequences(ids=(11, 22))
    model = GRUModel(hidden_size=2, num_layers=1)
    model.fitted = True
    model.provenance = {"baseline_onnx_sha256": "synthetic-baseline"}
    original = model.fit_batch
    calls = 0

    def interrupt_after_first_batch(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("simulated Kaggle interruption")
        return original(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(model, "fit_batch", interrupt_after_first_batch)
        with pytest.raises(RuntimeError, match="simulated Kaggle interruption"):
            train_one_pass(
                model,
                path,
                tmp_path / "work",
                batch_size=1,
                chunk_length=256,
                checkpoint_every_groups=1,
            )
    assert list((tmp_path / "work/training-runs/run-0001").glob("batch-*"))

    resumed, summary = train_one_pass(
        model,
        path,
        tmp_path / "work",
        batch_size=1,
        chunk_length=256,
        checkpoint_every_groups=1,
    )
    assert summary["trained_sequences"] == 2
    assert resumed.fitted
    assert len(list((tmp_path / "work/training-runs/run-0002").glob("batch-*"))) >= 1
