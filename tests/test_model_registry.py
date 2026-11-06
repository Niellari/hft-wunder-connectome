"""Registry tests use real artifacts; no training or competition data are needed."""

import pytest
from omegaconf import OmegaConf

from hft.models import GRUModel, artifacts, load_model


@pytest.fixture
def artifact(tmp_path):
    model = GRUModel(hidden_size=2, num_layers=1)
    model.fitted = True
    path = tmp_path / "source"
    model.save(path)
    return path


@pytest.fixture
def evaluation():
    return dict(
        evaluation_id="local-001",
        source="local",
        score=0.42,
        protocol="valid-mini",
        dataset="valid: batches 11,22; official mask",
        environment="CPU 1 thread / torch",
        timing_scope="evaluation_total",
        execution_seconds=12.5,
        peak_ram_mb=320.0,
    )


def register(root, artifact, evaluation, **kwargs):
    return artifacts.register_model(
        root,
        artifact,
        instance_id="gru-v1-run-001",
        model_ref="models/gru/v1",
        author="researcher",
        evaluation=evaluation,
        **kwargs,
    )


def test_registration_keeps_loadable_weights_and_original_metadata(tmp_path, artifact, evaluation):
    # Arrange
    root = tmp_path / "registry"
    original = (artifact / "metadata.yaml").read_bytes()

    # Act
    record = register(root, artifact, evaluation)
    target = root / "models/gru-v1-run-001"
    restored = load_model(target)

    # Assert
    assert restored.architecture["hidden_size"] == 2
    assert (target / "weights.pt").read_bytes() == (artifact / "weights.pt").read_bytes()
    assert (artifact / "metadata.yaml").read_bytes() == original
    assert record["registry"]["evaluations"][0]["revisions"][0]["score"] == 0.42
    assert record["registry"]["training_commit"] is None


def test_epoch_checkpoint_can_be_registered(write_sequences, tmp_path, evaluation):
    # Arrange
    from test_checkpoints import epoch_checkpoint_parts

    model, state, _, payload = epoch_checkpoint_parts(write_sequences)
    source = tmp_path / "epoch"
    artifacts.save_model(
        model,
        source,
        training_state=state,
        best_weights=model.network.state_dict(),
        resume_payload=payload,
    )

    # Act
    record = register(tmp_path / "registry", source, evaluation)
    target = tmp_path / "registry/models/gru-v1-run-001"
    loaded = load_model(target)

    # Assert
    assert record["format_version"] == 4
    assert loaded._resume_state.continuation_mode == "restore_optimizer"
    assert loaded._resume_payload is not None
    assert (source / "weights.pt").read_bytes() == (target / "weights.pt").read_bytes()
    assert len(artifacts.read_registry(tmp_path / "registry")) == 1


def test_identical_request_is_idempotent(tmp_path, artifact, evaluation):
    # Arrange
    root = tmp_path / "registry"
    register(root, artifact, evaluation)
    before = (root / "models/gru-v1-run-001/metadata.yaml").read_bytes()

    # Act
    register(root, artifact, evaluation)

    # Assert
    assert (root / "models/gru-v1-run-001/metadata.yaml").read_bytes() == before


def test_supplement_and_correction_retain_history(tmp_path, artifact, evaluation):
    # Arrange
    root = tmp_path / "registry"
    register(root, artifact, evaluation)
    test = dict(evaluation_id="test-001", source="test_system", score=0.45, author="tester")

    # Act
    artifacts.record_evaluation(root, "gru-v1-run-001", test)
    artifacts.record_evaluation(
        root,
        "gru-v1-run-001",
        dict(evaluation_id="test-001", peak_ram_mb=400),
        mode="supplement",
        reason="Test system reported RAM",
    )
    artifacts.record_evaluation(
        root,
        "gru-v1-run-001",
        dict(evaluation_id="test-001", score=0.44),
        mode="correct",
        reason="Corrected transcription",
    )
    record = artifacts.read_registry(root)[0]

    # Assert
    history = record["registry"]["evaluations"][1]["revisions"]
    assert [item["score"] for item in history] == [0.45, 0.45, 0.44]
    assert history[-1]["peak_ram_mb"] == 400
    assert history[-1]["measurement_origin"] == "user_reported"


@pytest.mark.parametrize(
    "field,value",
    [
        ("score", float("nan")),
        ("score", 1.1),
        ("execution_seconds", -1),
        ("peak_ram_mb", float("inf")),
        ("score", True),
        ("protocol", ""),
    ],
)
def test_invalid_measurement_is_not_published(tmp_path, artifact, evaluation, field, value):
    # Arrange
    root = tmp_path / "registry"
    evaluation[field] = value

    # Act / Assert
    with pytest.raises(ValueError):
        register(root, artifact, evaluation)
    assert not (root / "models/gru-v1-run-001").exists()


def test_corrupted_weights_block_registry_read(tmp_path, artifact, evaluation):
    # Arrange
    root = tmp_path / "registry"
    register(root, artifact, evaluation)
    (root / "models/gru-v1-run-001/weights.pt").write_bytes(b"corrupt")

    # Act / Assert
    with pytest.raises(ValueError, match="checksum"):
        artifacts.read_registry(root)


def test_source_family_must_match_preset(tmp_path, artifact, evaluation):
    # Arrange
    root = tmp_path / "registry"

    # Act / Assert
    with pytest.raises(ValueError, match="family"):
        artifacts.register_model(
            root,
            artifact,
            instance_id="wrong",
            model_ref="models/deeplob/v3",
            author="researcher",
            evaluation=evaluation,
        )


def test_unknown_preset_and_missing_weights_are_rejected(tmp_path, artifact, evaluation):
    # Arrange
    root = tmp_path / "registry"

    # Act / Assert
    with pytest.raises(ValueError):
        artifacts.register_model(
            root,
            artifact,
            instance_id="unknown",
            model_ref="models/gru/v999",
            author="researcher",
            evaluation=evaluation,
        )
    (artifact / "weights.pt").unlink()
    with pytest.raises(ValueError):
        register(root, artifact, evaluation)


@pytest.mark.parametrize("instance_id", ["../outside", "/tmp/outside", "Mixed", "a/b"])
def test_registry_paths_cannot_escape(tmp_path, artifact, evaluation, instance_id):
    # Arrange
    root = tmp_path / "registry"

    # Act / Assert
    with pytest.raises(ValueError):
        artifacts.register_model(
            root,
            artifact,
            instance_id=instance_id,
            model_ref="models/gru/v1",
            author="researcher",
            evaluation=evaluation,
        )


def test_duplicate_weights_cannot_be_registered_under_new_id(tmp_path, artifact, evaluation):
    # Arrange
    root = tmp_path / "registry"
    register(root, artifact, evaluation)

    # Act / Assert
    with pytest.raises(ValueError, match="already registered"):
        artifacts.register_model(
            root,
            artifact,
            instance_id="duplicate",
            model_ref="models/gru/v1",
            author="researcher",
            evaluation=evaluation,
        )


def test_conflicting_add_requires_explicit_correction(tmp_path, artifact, evaluation):
    # Arrange
    root = tmp_path / "registry"
    register(root, artifact, evaluation)
    changed = dict(evaluation, score=0.5)

    # Act / Assert
    with pytest.raises(ValueError, match="correction"):
        artifacts.record_evaluation(root, "gru-v1-run-001", changed)
    with pytest.raises(ValueError):
        artifacts.record_evaluation(root, "gru-v1-run-001", changed, mode="supplement")


def test_symlink_weights_and_changed_metadata_are_rejected(tmp_path, artifact, evaluation):
    # Arrange
    root = tmp_path / "registry"
    register(root, artifact, evaluation)
    path = root / "models/gru-v1-run-001/metadata.yaml"
    metadata = OmegaConf.to_container(OmegaConf.load(path))
    metadata["architecture"]["hidden_size"] = 7
    OmegaConf.save(OmegaConf.create(metadata), path)

    # Act / Assert
    with pytest.raises(ValueError, match="checksum"):
        artifacts.read_registry(root)
    source = tmp_path / "linked"
    source.mkdir()
    try:
        (source / "weights.pt").symlink_to(artifact / "weights.pt")
    except OSError as error:
        pytest.skip(f"symbolic links are unavailable in this environment: {error}")
    (source / "metadata.yaml").write_bytes((artifact / "metadata.yaml").read_bytes())
    with pytest.raises(ValueError, match="symlink"):
        register(tmp_path / "other", source, evaluation)


def test_deeplob_artifact_registration(tmp_path, evaluation):
    # Arrange
    from hft.models import DeepLOBModel

    source = tmp_path / "deeplob"
    model = DeepLOBModel(early_temporal_layers=0, late_temporal_layers=1)
    model.fitted = True
    model.save(source)

    # Act
    record = artifacts.register_model(
        tmp_path / "registry",
        source,
        instance_id="deeplob-v3-run-001",
        model_ref="models/deeplob/v3",
        author="researcher",
        evaluation=evaluation,
    )

    # Assert
    assert record["kind"] == "deeplob"


def test_metadata_history_tampering_is_detected(tmp_path, artifact, evaluation):
    # Arrange
    root = tmp_path / "registry"
    register(root, artifact, evaluation)
    path = root / "models/gru-v1-run-001/metadata.yaml"
    metadata = OmegaConf.to_container(OmegaConf.load(path))
    metadata["registry"]["evaluations"][0]["revisions"][0]["score"] = float("inf")
    OmegaConf.save(OmegaConf.create(metadata), path)

    # Act / Assert
    with pytest.raises(ValueError):
        artifacts.read_registry(root)


def test_submission_symlink_cannot_write_outside_registry(tmp_path, artifact, evaluation):
    # Arrange
    import zipfile

    root = tmp_path / "registry"
    register(root, artifact, evaluation)
    outside = tmp_path / "outside"
    outside.mkdir()
    try:
        (root / "models/gru-v1-run-001/submissions").symlink_to(outside)
    except OSError as error:
        pytest.skip(f"symbolic links are unavailable in this environment: {error}")
    source = tmp_path / "submission.zip"
    with zipfile.ZipFile(source, "w") as archive:
        archive.writestr("solution.py", "# solution")

    # Act / Assert
    with pytest.raises(ValueError, match="symlink"):
        artifacts.attach_submission(
            root, "gru-v1-run-001", source, submission_id="submission-001", author="tester"
        )
    assert list(outside.iterdir()) == []


def test_supplement_attributes_revision_to_new_author(tmp_path, artifact, evaluation):
    # Arrange
    root = tmp_path / "registry"
    register(root, artifact, evaluation)
    artifacts.record_evaluation(
        root,
        "gru-v1-run-001",
        dict(evaluation_id="test-001", source="test_system", score=0.4, author="first"),
    )

    # Act
    record = artifacts.record_evaluation(
        root,
        "gru-v1-run-001",
        dict(evaluation_id="test-001", peak_ram_mb=100, author="second"),
        mode="supplement",
        reason="RAM became available",
    )

    # Assert
    revisions = record["registry"]["evaluations"][-1]["revisions"]
    assert revisions[0]["author"] == "first"
    assert revisions[1]["author"] == "second"


def test_oversized_weights_fail_before_loading(tmp_path, artifact, evaluation):
    # Arrange
    with (artifact / "weights.pt").open("r+b") as stream:
        stream.truncate(100 * 1024 * 1024)

    # Act / Assert
    with pytest.raises(ValueError, match="100 MiB"):
        register(tmp_path / "registry", artifact, evaluation)


def test_nonfinite_weights_cannot_be_registered(tmp_path, artifact, evaluation):
    # Arrange
    import torch

    weights = torch.load(artifact / "weights.pt", weights_only=True)
    next(iter(weights["current"].values())).fill_(float("nan"))
    torch.save(weights, artifact / "weights.pt")

    # Act / Assert
    with pytest.raises(ValueError, match="nonfinite"):
        register(tmp_path / "registry", artifact, evaluation)


def test_unknown_environment_and_dataset_can_be_supplemented(tmp_path, artifact, evaluation):
    # Arrange
    root = tmp_path / "registry"
    register(root, artifact, evaluation)
    artifacts.record_evaluation(
        root, "gru-v1-run-001", dict(evaluation_id="test-001", source="test_system", score=0.4)
    )

    # Act
    record = artifacts.record_evaluation(
        root,
        "gru-v1-run-001",
        dict(evaluation_id="test-001", environment="test-cpu", dataset="hidden test"),
        mode="supplement",
        reason="Test context became available",
    )

    # Assert
    latest = record["registry"]["evaluations"][-1]["revisions"][-1]
    assert latest["environment"] == "test-cpu"
    assert latest["dataset"] == "hidden test"
    with pytest.raises(ValueError, match="new evaluation ID"):
        artifacts.record_evaluation(
            root,
            "gru-v1-run-001",
            dict(evaluation_id="test-001", environment="another-cpu"),
            mode="correct",
            reason="Different run",
        )


def test_submission_can_recover_after_metadata_write_failure(
    tmp_path, artifact, evaluation, monkeypatch
):
    # Arrange
    import zipfile

    root = tmp_path / "registry"
    register(root, artifact, evaluation)
    source = tmp_path / "submission.zip"
    with zipfile.ZipFile(source, "w") as archive:
        archive.writestr("solution.py", "# exact solution")
    original = artifacts._registry_write_metadata

    def fail_write(*args):
        raise OSError("disk full")

    monkeypatch.setattr(artifacts, "_registry_write_metadata", fail_write)

    # Act / Assert
    with pytest.raises(OSError, match="disk full"):
        artifacts.attach_submission(
            root, "gru-v1-run-001", source, submission_id="submission-001", author="tester"
        )
    monkeypatch.setattr(artifacts, "_registry_write_metadata", original)
    record = artifacts.attach_submission(
        root, "gru-v1-run-001", source, submission_id="submission-001", author="tester"
    )
    assert record["registry"]["submissions"][0]["submission_id"] == "submission-001"


def test_user_ram_supplement_retains_imported_score_provenance(tmp_path, artifact, evaluation):
    # Arrange
    root = tmp_path / "registry"
    evaluation.pop("peak_ram_mb")
    evaluation["measurement_origin"] = "imported_report"
    register(root, artifact, evaluation)

    # Act
    record = artifacts.record_evaluation(
        root,
        "gru-v1-run-001",
        dict(evaluation_id="local-001", peak_ram_mb=350),
        mode="supplement",
        reason="User reports peak RAM",
    )

    # Assert
    latest = record["registry"]["evaluations"][0]["revisions"][-1]
    assert latest["metric_origins"]["score"] == "imported_report"
    assert latest["metric_origins"]["peak_ram_mb"] == "user_reported"
    assert latest["measurement_origin"] == "mixed"


@pytest.fixture
def submission_zip(tmp_path):
    import json
    import zipfile

    import onnx
    from onnx import TensorProto, helper

    features = helper.make_tensor_value_info("features", TensorProto.FLOAT, [1, 1, 112])
    hidden = helper.make_tensor_value_info("hidden", TensorProto.FLOAT, [1, 1, 2])
    prediction = helper.make_tensor_value_info("prediction", TensorProto.FLOAT, [1, 1, 2])
    next_hidden = helper.make_tensor_value_info("next_hidden", TensorProto.FLOAT, [1, 1, 2])
    constant = helper.make_tensor("value", TensorProto.FLOAT, [1, 1, 2], [0.0, 0.0])
    graph = helper.make_graph(
        [
            helper.make_node("Constant", [], ["prediction"], value=constant),
            helper.make_node("Identity", ["hidden"], ["next_hidden"]),
        ],
        "registry-test",
        [features, hidden],
        [prediction, next_hidden],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 10
    path = tmp_path / "submission.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("model.onnx", onnx.ModelProto.SerializeToString(model))
        archive.writestr(
            "deployment.json",
            json.dumps(
                dict(
                    format_version=2,
                    input_size=112,
                    num_layers=1,
                    hidden_size=2,
                )
            ),
        )
        archive.writestr(
            "solution.py",
            "raise RuntimeError('never execute imported code')\n"
            "class PredictionModel:\n    def predict(self, data_point): pass\n",
        )
    return path


def test_submission_registration_needs_no_checkpoint_or_local_score(tmp_path, submission_zip):
    # Arrange
    root = tmp_path / "registry"
    initial = dict(
        evaluation_id="test-001", source="test_system", score=0.59974, execution_seconds=3000
    )

    # Act
    record = artifacts.register_model(
        root,
        submission_zip,
        instance_id="gru-v2-zip-001",
        model_ref="models/gru/v2",
        author="user",
        evaluation=initial,
    )
    records = artifacts.read_registry(root)

    # Assert
    assert len(records) == 1
    assert record["registry"]["artifact_type"] == "submission_zip"
    saved = root / "models/gru-v2-zip-001"
    assert not (saved / "weights.pt").exists()
    assert (saved / "submissions/submission-001.zip").read_bytes() == submission_zip.read_bytes()
    assert record["registry"]["evaluations"][0]["revisions"][0]["score"] == 0.59974
    assert record["registry"]["evaluations"][0]["revisions"][0]["peak_ram_mb"] is None
    assert record["resolved_config"] is None


def test_submission_registration_is_idempotent(tmp_path, submission_zip):
    # Arrange
    root = tmp_path / "registry"
    args = dict(
        instance_id="gru-v2-zip-001",
        model_ref="models/gru/v2",
        author="user",
        evaluation=dict(evaluation_id="test-001", source="test_system", score=0.5),
    )
    artifacts.register_model(root, submission_zip, **args)
    before = (root / "models/gru-v2-zip-001/metadata.yaml").read_bytes()

    # Act
    artifacts.register_model(root, submission_zip, **args)

    # Assert
    assert (root / "models/gru-v2-zip-001/metadata.yaml").read_bytes() == before


def test_zip_model_checksum_and_supplement_are_supported(tmp_path, submission_zip):
    # Arrange
    root = tmp_path / "registry"
    artifacts.register_model(
        root,
        submission_zip,
        instance_id="gru-v2-zip-001",
        model_ref="models/gru/v2",
        author="user",
        evaluation=dict(evaluation_id="test-001", source="test_system", score=0.5),
    )

    # Act
    record = artifacts.record_evaluation(
        root,
        "gru-v2-zip-001",
        dict(evaluation_id="test-001", execution_seconds=3000),
        mode="supplement",
        reason="Time now available",
    )

    # Assert
    assert record["registry"]["evaluations"][0]["revisions"][-1]["execution_seconds"] == 3000
    (root / "models/gru-v2-zip-001/submissions/submission-001.zip").write_bytes(b"bad")
    with pytest.raises(ValueError):
        artifacts.read_registry(root)


def test_zip_missing_deployment_is_not_published(tmp_path):
    # Arrange
    import zipfile

    path = tmp_path / "bad.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("solution.py", "# incomplete")

    # Act / Assert
    with pytest.raises(ValueError, match="deployment"):
        artifacts.register_model(
            tmp_path / "registry",
            path,
            instance_id="gru-v1-invalid",
            model_ref="models/gru/v1",
            author="user",
            evaluation=dict(evaluation_id="test-001", source="test_system", score=0.5),
        )
    assert not (tmp_path / "registry/models/gru-v1-invalid").exists()


def test_cli_registers_submission_and_builds_dashboard(tmp_path, submission_zip):
    # Arrange
    import subprocess
    import sys

    root = tmp_path / "registry"

    # Act
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "hft.scripts.workflows",
            "registry",
            "--root",
            str(root),
            "register",
            "--artifact",
            str(submission_zip),
            "--id",
            "gru-v2-zip-001",
            "--model-ref",
            "models/gru/v2",
            "--author",
            "user",
            "--evaluation-id",
            "test-001",
            "--source",
            "test_system",
            "--score",
            "0.59974",
            "--execution-seconds",
            "3000",
        ],
        text=True,
        capture_output=True,
    )

    # Assert
    assert result.returncode == 0, result.stderr
    record = artifacts.read_registry(root)[0]
    assert record["registry"]["evaluations"][0]["revisions"][0]["source"] == "test_system"
    assert (root / "index.html").is_file()
    assert (root / "models/gru-v2-zip-001/submissions/submission-001.zip").is_file()
