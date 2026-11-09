"""DeepLOB v2 loss A/B uses shared training and independently checked submissions."""

import json
import zipfile
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from participants.nikita.scripts.deeplob_v2_loss_ab import (
    create_matched_v2_models,
    export_deeplob_submissions,
    train_one_deeplob_pass,
)
from participants.nikita.scripts.gru_baseline_shared import fit_and_score_heads
from test_deeplob import small_model


def test_v2_models_start_with_identical_weights():
    # Arrange.
    repo = Path(__file__).resolve().parents[1]

    # Act.
    models = create_matched_v2_models(repo, seed=42)

    # Assert.
    first, second = models["weighted_mse"], models["tail_weighted_mse"]
    assert first is not second
    assert first.architecture == second.architecture
    assert first.architecture["early_temporal_layers"] == 0
    assert first.architecture["late_temporal_layers"] == 2
    assert first.architecture["auxiliary_encoder"] == "cnn"
    assert first.resolved_config["experiment"]["name"] == "deeplob-v2"
    for name, value in first.network.state_dict().items():
        assert torch.equal(value, second.network.state_dict()[name])
        assert value.data_ptr() != second.network.state_dict()[name].data_ptr()


def test_one_pass_records_tail_loss_and_reuses_artifact(write_sequences, tmp_path):
    # Arrange.
    train = write_sequences(ids=(11,))
    work = tmp_path / "tail_weighted_mse"
    model = small_model(early_temporal_layers=0, late_temporal_layers=0,
                        auxiliary_encoder="mlp", grouped_instruments=True)

    # Act.
    trained, first = train_one_deeplob_pass(
        model, train, work, loss_name="tail_weighted_mse", device="cpu",
        batch_size=1, chunk_length=5000, checkpoint_every_groups=1,
    )
    loaded, second = train_one_deeplob_pass(
        model, train, work, loss_name="tail_weighted_mse", device="cpu",
        batch_size=1, chunk_length=5000, checkpoint_every_groups=1,
    )

    # Assert.
    assert first["reused"] is False
    assert second["reused"] is True
    assert trained.resolved_config["training"]["loss"] == {"name": "tail_weighted_mse"}
    assert trained.resolved_config["training"]["learning_rate"] == 1e-4
    assert json.loads((work / "training-inputs.json").read_text())["loss_name"] == (
        "tail_weighted_mse"
    )
    assert json.loads((work / "training-inputs.json").read_text())["learning_rate"] == 1e-4
    assert (work / "trained-model/weights.pt").is_file()
    for name, value in trained.network.state_dict().items():
        assert torch.equal(value, loaded.network.state_dict()[name])


def test_deeplob_export_has_raw_and_two_calibrated_heads(tmp_path):
    # Arrange.
    repo = Path(__file__).resolve().parents[1]
    model = small_model(early_temporal_layers=0, late_temporal_layers=0,
                        auxiliary_encoder="mlp", grouped_instruments=True)
    model.fitted = True
    work = tmp_path / "weighted_mse"
    artifact = work / "trained-model"
    model.save(artifact)
    report = {"coefficients": {
        "raw": None,
        "linear": [[1.1, 0.1], [0.9, -0.2]],
        "sigmoid": [[1.2, 0.1], [1.3, -0.1]],
    }}

    # Act.
    outputs = export_deeplob_submissions(
        artifact, work, report, project_root=repo
    )

    # Assert.
    assert set(outputs) == {"raw", "linear", "sigmoid"}
    for kind, path in outputs.items():
        assert path.name == f"submission-{kind}.zip"
        with zipfile.ZipFile(path) as archive:
            assert archive.testzip() is None
            assert {"solution.py", "model.onnx", "deployment.json"}.issubset(
                archive.namelist()
            )
            if kind != "raw":
                assert json.loads(archive.read("head.json"))["kind"] == kind


def test_existing_head_fitter_scores_deeplob_on_disjoint_batches(write_sequences, tmp_path):
    # Arrange.
    def varying(columns):
        columns["i0_p0"] = np.sin(columns["step_in_seq"] / 100).astype(np.float32)

    valid = write_sequences(ids=(11, 22), change=varying)
    mask = tmp_path / "valid_mask.parquet"
    pq.write_table(
        pq.read_table(valid, columns=["seq_ix", "step_in_seq", "is_scored"]),
        mask,
        row_group_size=20_000,
    )
    model = small_model(early_temporal_layers=0, late_temporal_layers=0,
                        auxiliary_encoder="mlp", grouped_instruments=True)
    model.fitted = True
    artifact = tmp_path / "trained-model"
    model.save(artifact)

    # Act.
    report = fit_and_score_heads(
        model, valid, mask, tmp_path / "work", model_path=artifact / "weights.pt"
    )

    # Assert.
    assert set(report["scores"]) == {"raw", "linear", "sigmoid"}
    assert set(report["discovery_ids"]).isdisjoint(report["verification_ids"])
    assert (tmp_path / "work/heads-report.json").is_file()
