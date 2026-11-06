"""End-to-end registry CLI and offline dashboard contracts."""

import json
import subprocess
import sys
import zipfile

import pytest
from omegaconf import OmegaConf

from hft.models import GRUModel, artifacts
from hft.scripts import workflows


@pytest.fixture
def registry_input(tmp_path):
    model = GRUModel(hidden_size=2, num_layers=1)
    model.fitted = True
    source = tmp_path / "artifact"
    model.save(source)
    request = dict(
        instance_id="gru-v1-run-001",
        model_ref="models/gru/v1",
        author="tester",
        label='Example </script><script>alert("x")</script>',
        evaluation=dict(
            evaluation_id="local-001",
            source="local",
            score=0.4,
            protocol="dev-2",
            dataset="valid batches 1,2",
        ),
    )
    path = tmp_path / "request.yaml"
    OmegaConf.save(OmegaConf.create(request), path)
    return source, path


def cli(root, *args):
    return subprocess.run(
        [sys.executable, "-m", "hft.scripts.workflows", "registry", "--root", str(root), *args],
        text=True,
        capture_output=True,
    )


def test_training_summary_can_be_added_and_supplemented(tmp_path, registry_input):
    # Arrange
    source, request = registry_input
    root = tmp_path / "registry"
    assert (
        cli(root, "register", "--artifact", str(source), "--request", str(request)).returncode == 0
    )
    before = artifacts.read_registry(root)[0]["registry"]

    # Act
    added = cli(
        root,
        "training",
        "--id",
        "gru-v1-run-001",
        "--batches",
        "32",
        "--epochs",
        "2",
        "--dataset",
        "train.parquet; sample seed 42",
        "--author",
        "tester",
    )
    supplemented = cli(
        root,
        "training",
        "--id",
        "gru-v1-run-001",
        "--rows",
        "640000",
        "--note",
        "32 distinct batches reused in both epochs",
        "--author",
        "tester",
    )

    # Assert
    assert added.returncode == 0, added.stderr
    assert supplemented.returncode == 0, supplemented.stderr
    after = artifacts.read_registry(root)[0]["registry"]
    summary = after["training_summary"]
    assert (summary["batches"], summary["epochs"], summary["rows"]) == (32, 2, 640000)
    assert summary["dataset"] == "train.parquet; sample seed 42"
    assert after["weights_sha256"] == before["weights_sha256"]
    assert after["artifact_sha256"] == before["artifact_sha256"]
    assert after["evaluations"] == before["evaluations"]
    html = (root / "index.html").read_text(encoding="utf-8")
    assert "Обучающих батчей" in html
    assert "Эпох" in html


@pytest.mark.parametrize("value", ["-1", "1.5"])
def test_training_summary_rejects_invalid_counts(tmp_path, registry_input, value):
    # Arrange
    source, request = registry_input
    root = tmp_path / "registry"
    cli(root, "register", "--artifact", str(source), "--request", str(request))
    before = (root / "models/gru-v1-run-001/metadata.yaml").read_bytes()

    # Act
    result = cli(
        root, "training", "--id", "gru-v1-run-001", "--batches", value, "--author", "tester"
    )

    # Assert
    assert result.returncode != 0
    assert (root / "models/gru-v1-run-001/metadata.yaml").read_bytes() == before


def test_training_summary_rejects_unknown_instance(tmp_path):
    # Arrange
    root = tmp_path / "registry"

    # Act
    result = cli(root, "training", "--id", "missing", "--epochs", "1", "--author", "tester")

    # Assert
    assert result.returncode != 0
    assert "unknown model instance" in result.stderr


def test_command_registers_real_artifact_and_generates_safe_offline_html(tmp_path, registry_input):
    # Arrange
    source, request = registry_input
    root = tmp_path / "registry"

    # Act
    result = cli(root, "register", "--artifact", str(source), "--request", str(request))

    # Assert
    assert result.returncode == 0, result.stderr
    assert (root / "models/gru-v1-run-001/weights.pt").is_file()
    html = (root / "index.html").read_text(encoding="utf-8")
    assert '</script><script>alert("x")</script>' not in html
    assert "\\u003c/script" in html
    assert "fetch(" not in html
    assert json.loads(result.stdout)["instance_id"] == "gru-v1-run-001"


def test_partial_test_result_and_ram_units_can_be_supplemented(tmp_path, registry_input):
    # Arrange
    source, request = registry_input
    root = tmp_path / "registry"
    assert (
        cli(root, "register", "--artifact", str(source), "--request", str(request)).returncode == 0
    )

    # Act
    result = cli(
        root,
        "evaluate",
        "--id",
        "gru-v1-run-001",
        "--evaluation-id",
        "test-001",
        "--source",
        "test_system",
        "--score",
        "0.5",
    )
    supplement = cli(
        root,
        "evaluate",
        "--id",
        "gru-v1-run-001",
        "--evaluation-id",
        "test-001",
        "--mode",
        "supplement",
        "--reason",
        "RAM reported later",
        "--peak-ram",
        "100",
        "--ram-unit",
        "MiB",
    )

    # Assert
    assert result.returncode == 0, result.stderr
    assert supplement.returncode == 0, supplement.stderr
    latest = artifacts.read_registry(root)[0]["registry"]["evaluations"][-1]["revisions"][-1]
    assert latest["peak_ram_mb"] == pytest.approx(104.8576)
    assert latest.get("submission_id") is None


def test_report_import_preserves_evaluation_timing_scope(tmp_path, registry_input):
    # Arrange
    source, request = registry_input
    root = tmp_path / "registry"
    cli(root, "register", "--artifact", str(source), "--request", str(request))
    report = tmp_path / "report.json"
    report.write_text(
        json.dumps(
            dict(
                weighted_pearson=0.43,
                t0=0.4,
                t1=0.46,
                elapsed_seconds=10.0,
                split="valid",
                rows_seen=40000,
            )
        )
    )

    # Act
    result = cli(
        root,
        "evaluate",
        "--id",
        "gru-v1-run-001",
        "--evaluation-id",
        "local-002",
        "--report",
        str(report),
        "--protocol",
        "dev-2",
        "--dataset",
        "valid batches 1,2",
    )

    # Assert
    assert result.returncode == 0, result.stderr
    latest = artifacts.read_registry(root)[0]["registry"]["evaluations"][-1]["revisions"][-1]
    assert latest["score"] == 0.43
    assert latest["execution_seconds"] == 10.0
    assert latest["peak_ram_mb"] is None
    assert latest["timing_scope"] == "evaluation_total"
    assert latest["measurement_origin"] == "imported_report"


def test_corruption_preserves_previous_dashboard(tmp_path, registry_input):
    # Arrange
    source, request = registry_input
    root = tmp_path / "registry"
    cli(root, "register", "--artifact", str(source), "--request", str(request))
    html = root / "index.html"
    before = html.read_bytes()
    (root / "models/gru-v1-run-001/weights.pt").write_bytes(b"bad")

    # Act
    result = cli(root, "build")

    # Assert
    assert result.returncode != 0
    assert "checksum" in result.stderr
    assert html.read_bytes() == before


def test_empty_dashboard_build_is_deterministic(tmp_path):
    # Arrange
    root = tmp_path / "registry"

    # Act
    output = workflows.build_registry_dashboard(root)
    before = output.read_bytes()
    workflows.build_registry_dashboard(root)

    # Assert
    assert output.read_bytes() == before
    assert "Модели ещё не зарегистрированы" in output.read_text(encoding="utf-8")


def test_submission_bytes_and_reference_are_preserved(tmp_path, registry_input):
    # Arrange
    source, request = registry_input
    root = tmp_path / "registry"
    cli(root, "register", "--artifact", str(source), "--request", str(request))
    submission = tmp_path / "submission.zip"
    with zipfile.ZipFile(submission, "w") as archive:
        archive.writestr("solution.py", "# exact submission")

    # Act
    result = cli(
        root,
        "submission",
        "--id",
        "gru-v1-run-001",
        "--file",
        str(submission),
        "--submission-id",
        "submission-001",
        "--author",
        "tester",
    )
    evaluation = cli(
        root,
        "evaluate",
        "--id",
        "gru-v1-run-001",
        "--evaluation-id",
        "test-001",
        "--source",
        "test_system",
        "--score",
        "0.5",
        "--submission-id",
        "submission-001",
    )

    # Assert
    assert result.returncode == 0, result.stderr
    assert evaluation.returncode == 0, evaluation.stderr
    assert (
        root / "models/gru-v1-run-001/submissions/submission-001.zip"
    ).read_bytes() == submission.read_bytes()


def test_report_with_wrong_artifact_is_not_attached(tmp_path, registry_input):
    # Arrange
    source, request = registry_input
    root = tmp_path / "registry"
    cli(root, "register", "--artifact", str(source), "--request", str(request))
    other = GRUModel(hidden_size=3, num_layers=1)
    other.fitted = True
    other.save(tmp_path / "other")
    report = tmp_path / "wrong.json"
    report.write_text(
        json.dumps(dict(weighted_pearson=0.9, elapsed_seconds=10, artifact=str(tmp_path / "other")))
    )

    # Act
    result = cli(
        root,
        "evaluate",
        "--id",
        "gru-v1-run-001",
        "--evaluation-id",
        "wrong",
        "--report",
        str(report),
        "--protocol",
        "valid",
        "--dataset",
        "batches 1,2",
    )

    # Assert
    assert result.returncode != 0
    assert "artifact" in result.stderr
    assert len(artifacts.read_registry(root)[0]["registry"]["evaluations"]) == 1


def test_mib_supplement_keeps_existing_note_and_new_author(tmp_path, registry_input):
    # Arrange
    source, request = registry_input
    root = tmp_path / "registry"
    cli(root, "register", "--artifact", str(source), "--request", str(request))
    cli(
        root,
        "evaluate",
        "--id",
        "gru-v1-run-001",
        "--evaluation-id",
        "test-001",
        "--source",
        "test_system",
        "--score",
        "0.5",
        "--note",
        "Original evidence",
        "--author",
        "first",
    )

    # Act
    result = cli(
        root,
        "evaluate",
        "--id",
        "gru-v1-run-001",
        "--evaluation-id",
        "test-001",
        "--mode",
        "supplement",
        "--reason",
        "Memory reported later",
        "--peak-ram",
        "100",
        "--ram-unit",
        "MiB",
        "--author",
        "second",
    )

    # Assert
    assert result.returncode == 0, result.stderr
    revisions = artifacts.read_registry(root)[0]["registry"]["evaluations"][-1]["revisions"]
    assert revisions[-1]["author"] == "second"
    assert revisions[-1]["note"].startswith("Original evidence")
    assert "100 MiB" in revisions[-1]["note"]
    assert revisions[-1]["peak_ram_mb"] == pytest.approx(104.8576)


def test_imported_score_and_user_ram_have_separate_origins(tmp_path, registry_input):
    # Arrange
    source, request = registry_input
    root = tmp_path / "registry"
    cli(root, "register", "--artifact", str(source), "--request", str(request))
    report = tmp_path / "report.json"
    report.write_text(json.dumps(dict(weighted_pearson=0.43, elapsed_seconds=10)))

    # Act
    result = cli(
        root,
        "evaluate",
        "--id",
        "gru-v1-run-001",
        "--evaluation-id",
        "local-002",
        "--report",
        str(report),
        "--protocol",
        "valid",
        "--dataset",
        "valid all batches",
        "--peak-ram",
        "350",
    )

    # Assert
    assert result.returncode == 0, result.stderr
    latest = artifacts.read_registry(root)[0]["registry"]["evaluations"][-1]["revisions"][-1]
    assert latest["measurement_origin"] == "mixed"
    assert latest["metric_origins"] == dict(
        score="imported_report", execution_seconds="imported_report", peak_ram_mb="user_reported"
    )
