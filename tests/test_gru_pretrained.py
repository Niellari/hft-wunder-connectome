"""Frozen ONNX calibration and deployment contracts."""

import numpy as np
import pytest

from hft.models import training


def test_affine_fit_uses_unclipped_predictions_and_clipped_labels():
    # Arrange
    p = np.array([[4.0, -3.0], [1.0, 2.0], [-2.0, 5.0], [8.0, 1.0]])
    y = np.array([[7.0, -1.0], [1.0, 1.5], [-1.0, 6.0], [0.5, -0.5]])
    yc = np.clip(y, -2, 2)
    expected = []
    for side in range(2):
        design = np.column_stack([p[:, side], np.ones(4)])
        weight = np.sqrt(np.abs(yc[:, side]))
        expected.append(
            np.linalg.lstsq(design * weight[:, None], yc[:, side] * weight, rcond=None)[0]
        )

    # Act
    stats = training.AffineCalibrationStats()
    stats.add(y[:2], p[:2], np.ones(2, bool))
    other = training.AffineCalibrationStats()
    other.add(y[2:], p[2:], np.ones(2, bool))
    stats.merge(training.AffineCalibrationStats.from_dict(other.to_dict()))
    result = stats.fit()

    # Assert
    np.testing.assert_allclose(result["a"], np.array(expected)[:, 0], rtol=1e-6)
    np.testing.assert_allclose(result["b"], np.array(expected)[:, 1], rtol=1e-6)


@pytest.mark.parametrize(
    "labels,predictions",
    [(np.zeros((3, 2)), np.arange(6).reshape(3, 2)), (np.ones((3, 2)), np.ones((3, 2)))],
)
def test_affine_rejects_unidentifiable_fit(labels, predictions):
    # Arrange
    stats = training.AffineCalibrationStats()
    stats.add(labels, predictions, np.ones(3, bool))

    # Act / Assert
    with pytest.raises(ValueError, match="weight|variance"):
        stats.fit()


@pytest.fixture
def source_onnx(tmp_path):
    import onnx
    from onnx import TensorProto as T
    from onnx import helper as H
    from onnx import numpy_helper as N

    # Arrange: a small real recurrent graph with the baseline external contract.
    inputs = [H.make_tensor_value_info("features", T.FLOAT, [1, 1, 112])]
    inputs += [H.make_tensor_value_info(f"hidden_{i}", T.FLOAT, [1, 1, 128]) for i in range(2)]
    outputs = [H.make_tensor_value_info("prediction", T.FLOAT, [1, 1, 2])]
    outputs += [
        H.make_tensor_value_info(f"next_hidden_{i}", T.FLOAT, [1, 1, 128]) for i in range(2)
    ]
    nodes = [
        H.make_node("ReduceMean", ["features"], ["mean"], axes=[2], keepdims=1),
        H.make_node("Mul", ["mean", "scale"], ["delta"]),
        H.make_node("Add", ["hidden_0", "delta"], ["next_hidden_0"]),
        H.make_node("Add", ["hidden_1", "next_hidden_0"], ["next_hidden_1"]),
        H.make_node("ReduceMean", ["next_hidden_1"], ["context"], axes=[2], keepdims=1),
        H.make_node("Gather", ["features", "indices"], ["first"], axis=2),
        H.make_node("Add", ["first", "context"], ["prediction"]),
    ]
    graph = H.make_graph(
        nodes,
        "fixture",
        inputs,
        outputs,
        [
            N.from_array(np.array(0.01, np.float32), "scale"),
            N.from_array(np.array([0, 1], np.int64), "indices"),
        ],
    )
    model = H.make_model(graph, opset_imports=[H.make_opsetid("", 13)], ir_version=9)
    path = tmp_path / "source.onnx"
    onnx.save(model, path)
    return path


def test_pretrained_bound_matches_plain_and_preserves_results(source_onnx):
    # Arrange
    from hft.models.gru import PretrainedGRUModel

    model = PretrainedGRUModel(source_onnx)
    predictor = model.create_predictor(raw=True)
    plain = predictor.session
    state = [np.zeros((1, 1, 128), np.float32) for _ in range(2)]
    features = np.random.default_rng(42).normal(size=(103, 112)).astype(np.float32)

    # Act
    values = []
    for x in features:
        expected, *state = plain.run(
            None, dict(features=x.reshape(1, 1, 112), hidden_0=state[0], hidden_1=state[1])
        )
        actual = predictor.predict_step(x)
        values.append(actual)
        np.testing.assert_array_equal(actual, expected[0, 0])
        for left, right in zip(predictor.states, state, strict=True):
            np.testing.assert_array_equal(left, right)
    first = values[0].copy()
    predictor.reset()
    again = predictor.predict_step(features[0])

    # Assert
    np.testing.assert_array_equal(first, again)
    np.testing.assert_array_equal(values[0], first)
    assert not np.shares_memory(values[0], values[-1])


def test_pretrained_invalid_input_does_not_advance_state(source_onnx):
    # Arrange
    from hft.models.gru import PretrainedGRUModel

    model = PretrainedGRUModel(source_onnx)
    actual, reference = model.create_predictor(), model.create_predictor()
    x = np.ones(112, np.float32)
    actual.predict_step(x)
    reference.predict_step(x)

    # Act
    with pytest.raises(ValueError):
        actual.predict_step(np.full(112, np.nan))
    value = actual.predict_step(x)

    # Assert
    np.testing.assert_array_equal(value, reference.predict_step(x))
    with pytest.raises(ValueError, match="frozen|calibrat"):
        model.fit([], training=None)


def test_pretrained_artifact_roundtrip_and_hash(source_onnx, tmp_path):
    # Arrange
    from hft.models import load_model
    from hft.models.gru import PretrainedGRUModel

    model = PretrainedGRUModel(source_onnx, calibration=dict(a=[2.0, 3.0], b=[0.1, -0.2]))
    artifact = tmp_path / "artifact"

    # Act
    model.save(artifact)
    restored = load_model(artifact)
    x = np.ones(112, np.float32)

    # Assert
    np.testing.assert_array_equal(
        restored.create_predictor().predict_step(x), model.create_predictor().predict_step(x)
    )
    assert (artifact / "weights.onnx").read_bytes() == source_onnx.read_bytes()
    (artifact / "weights.onnx").write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="hash|checksum"):
        load_model(artifact)


@pytest.mark.parametrize(
    "calibration",
    [dict(a=[1], b=[0, 0]), dict(a=[float("nan"), 1], b=[0, 0]), dict(a=["1", 2], b=[0, 0])],
)
def test_pretrained_rejects_invalid_calibration(source_onnx, calibration):
    # Arrange
    from hft.models.gru import PretrainedGRUModel

    # Act / Assert
    with pytest.raises(ValueError, match="calibration"):
        PretrainedGRUModel(source_onnx, calibration=calibration)


def test_pretrained_submission_and_registry(source_onnx, tmp_path):
    # Arrange
    from hft.models.artifacts import _registry_submission_info, read_registry, register_model
    from hft.models.gru import PretrainedGRUModel
    from hft.submission.builder import build_submission

    model = PretrainedGRUModel(source_onnx, calibration=dict(a=[0.7, 1.2], b=[-0.1, 0.2]))
    artifact = tmp_path / "artifact"
    model.save(artifact)
    output = tmp_path / "submission.zip"
    root = tmp_path / "registry"

    # Act
    report = build_submission(artifact, output, project_root=tmp_path)
    info = _registry_submission_info(output)
    record = register_model(
        root,
        artifact,
        instance_id="gru-v3-test",
        model_ref="models/gru/v3",
        author="test",
        evaluation=dict(
            evaluation_id="local-test",
            source="local",
            score=0.4,
            protocol="synthetic",
            dataset="fixture",
            environment="cpu",
            timing_scope="evaluation_total",
        ),
    )
    records = read_registry(root)

    # Assert
    assert report["isolated_check"] and report["max_absolute_error"] == 0
    assert info["kind"] == "gru"
    assert record["registry"]["artifact_type"] == "onnx"
    assert len(records) == 1
    assert (root / "models/gru-v3-test/weights.onnx").read_bytes() == source_onnx.read_bytes()


def test_calibration_workflow_resumes_and_uses_only_discovery(
    source_onnx, write_sequences, tmp_path
):
    # Arrange
    from omegaconf import OmegaConf

    from hft.models import load_model
    from hft.scripts.workflows import calibrate_from_config, calibration_split

    path = write_sequences(ids=(11, 22, 33, 44))
    discovery, verification = calibration_split([11, 22, 33, 44], 20261105)
    cfg = OmegaConf.create(
        dict(
            project_root=str(tmp_path),
            model=dict(_target_="hft.models.gru.PretrainedGRUModel", source=str(source_onnx)),
            data=dict(valid=str(path), valid_mask=None, max_sequences=None, feature_columns=None),
            calibration=dict(seed=20261105, cache="cache", log_every_batches=0),
            outputs=dict(artifact="artifact", report="report.json"),
        )
    )

    # Act
    first = calibrate_from_config(cfg)
    coefficients = load_model(tmp_path / "artifact").calibration
    resumed = calibrate_from_config(cfg)

    def alter_verification(columns):
        if int(columns["seq_ix"][0]) in verification:
            columns["t0"] *= -0.3
            columns["t1"] *= -0.5

    modified = write_sequences(
        name="changed.parquet", ids=(11, 22, 33, 44), change=alter_verification
    )
    cfg.data.valid = str(modified)
    cfg.outputs.artifact, cfg.outputs.report = "artifact-changed", "report-changed.json"
    changed = calibrate_from_config(cfg)

    # Assert
    assert set(discovery).isdisjoint(verification)
    assert len(discovery) == len(verification) == 2
    assert first["calibration"] == coefficients == changed["calibration"]
    assert resumed["calibrated"]["weighted_pearson"] == first["calibrated"]["weighted_pearson"]
    assert first["identity"] != changed["identity"]
    assert first["calibrated"]["weighted_pearson"] != changed["calibrated"]["weighted_pearson"]
    assert first["raw"]["blocks"] == first["calibrated"]["blocks"] == 2


def test_calibration_split_matches_documented_hash_order():
    # Arrange
    import hashlib

    from hft.scripts.workflows import calibration_split

    ids = [11, 22, 33, 44, 55]
    expected = sorted(
        ids,
        key=lambda i: (hashlib.blake2b(f"20261105:split:{i}".encode(), digest_size=16).digest(), i),
    )

    # Act
    discovery, verification = calibration_split(list(reversed(ids)), 20261105)

    # Assert
    assert discovery == expected[:2] and verification == expected[2:]


def test_failed_onnx_step_preserves_last_accepted_state(source_onnx):
    # Arrange
    import onnx
    from onnx import numpy_helper

    from hft.models.gru import PretrainedGRUModel

    graph = onnx.load(source_onnx)
    graph.graph.initializer[0].CopyFrom(
        numpy_helper.from_array(np.array(1e37, np.float32), "scale")
    )
    onnx.save(graph, source_onnx)
    model = PretrainedGRUModel(source_onnx)
    actual, reference = model.create_predictor(raw=True), model.create_predictor(raw=True)
    x = np.zeros(112, np.float32)
    actual.predict_step(x)
    reference.predict_step(x)

    # Act
    with pytest.raises(ValueError, match="nonfinite"):
        actual.predict_step(np.full(112, 100, np.float32))
    value = actual.predict_step(x)

    # Assert
    np.testing.assert_array_equal(value, reference.predict_step(x))
    np.testing.assert_array_equal(actual.states, reference.states)


def test_corrupted_cache_cannot_be_reused(tmp_path):
    # Arrange
    import json

    from hft.scripts.workflows import _calibration_cache

    path = tmp_path / "stats.json"
    _calibration_cache(path, "identity", "discovery", 11, lambda: dict(value=4))
    item = json.loads(path.read_text())
    item["stats"]["value"] = 5
    path.write_text(json.dumps(item))

    # Act / Assert
    with pytest.raises(ValueError, match="invalid calibration cache"):
        _calibration_cache(path, "identity", "discovery", 11, lambda: dict(value=4))


def test_cache_identity_rejects_changed_coefficients(tmp_path):
    # Arrange
    from hft.scripts.workflows import _calibration_cache

    path = tmp_path / "stats.json"
    _calibration_cache(path, "coefficients-a", "verification", 11, lambda: dict(value=4))

    # Act / Assert
    with pytest.raises(ValueError, match="invalid calibration cache"):
        _calibration_cache(path, "coefficients-b", "verification", 11, lambda: dict(value=4))


def test_affine_rejects_constant_predictions_with_nonuniform_weights():
    # Arrange
    y = np.random.default_rng(9).uniform(-2, 2, (20000, 2))
    p = np.full((20000, 2), 100, np.float32)
    stats = training.AffineCalibrationStats()
    stats.add(y, p, np.ones(20000, bool))

    # Act / Assert
    with pytest.raises(ValueError, match="variance"):
        stats.fit()
