"""ONNX parity, explicit state and standalone runtime compatibility."""

import importlib.util
import json
import zipfile
from types import SimpleNamespace

import numpy as np
import onnxruntime as ort
import pytest
from test_deeplob import small_model


def test_onnx_matches_all_states_for_131_steps(tmp_path):
    # Arrange
    from hft.submission.export import export_deeplob

    model = small_model()
    model.fitted = True
    export_deeplob(model, tmp_path / "model.onnx")
    session = ort.InferenceSession(str(tmp_path / "model.onnx"), providers=["CPUExecutionProvider"])
    predictor = model.create_predictor()
    state = [v.numpy() for v in predictor.state]
    features = np.random.default_rng(42).normal(0, 0.2, (131, 112)).astype(np.float32)

    # Act / Assert
    for row in features:
        actual = session.run(
            None, {"features": row[None, None], **{f"state_{i}": v for i, v in enumerate(state)}}
        )
        expected = predictor.predict_step(row)
        np.testing.assert_allclose(actual[0][0, 0], expected, rtol=1e-4, atol=1e-5)
        state = actual[1:]
        assert len(state) == 23
        for value, reference in zip(state, predictor.state, strict=True):
            np.testing.assert_allclose(value, reference.numpy(), rtol=1e-4, atol=1e-5)
    with pytest.raises(FileExistsError):
        export_deeplob(model, tmp_path / "model.onnx")


@pytest.fixture(params=["gru", "deeplob"])
def deployed(request, tmp_path):
    from hft.models import GRUModel
    from hft.submission.builder import build_submission

    model = small_model() if request.param == "deeplob" else GRUModel(hidden_size=2, num_layers=1)
    model.fitted = True
    artifact = tmp_path / "artifact"
    model.save(artifact)
    output = tmp_path / "submission.zip"
    report = build_submission(artifact, output, project_root=tmp_path)
    with zipfile.ZipFile(output) as archive:
        assert set(archive.namelist()) == {"solution.py", "model.onnx", "deployment.json"}
        archive.extractall(tmp_path / "extracted")
    spec = importlib.util.spec_from_file_location(
        "test_deployed_model", tmp_path / "extracted/solution.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, model, report, artifact, output


def test_runtime_warmup_reset_order_and_zip(deployed, tmp_path):
    # Arrange
    from hft.submission.builder import build_submission

    module, model, report, artifact, output = deployed
    runtime = module.PredictionModel()
    features = np.random.default_rng(17).normal(size=(131, 112)).astype(np.float32)
    results = []

    # Act
    for seq in (11, 22, 11):
        predictor = model.create_predictor()
        predictions = []
        for step, row in enumerate(features):
            actual = runtime.predict(
                SimpleNamespace(seq_ix=seq, step_in_seq=step, need_prediction=step >= 99, state=row)
            )
            expected = predictor.predict_step(row)
            if step < 99:
                assert actual is None
            else:
                np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)
                predictions.append(actual)
        results.append(predictions)

    # Assert
    np.testing.assert_array_equal(results[0], results[1])
    np.testing.assert_array_equal(results[0], results[2])
    assert report["isolated_check"] and report["size_bytes"] <= 20_000_000
    with pytest.raises(FileExistsError):
        build_submission(artifact, output, project_root=tmp_path)
    for step, width, value in ((133, 112, 0), (131, 111, 0), (131, 112, np.nan)):
        with pytest.raises(ValueError):
            runtime.predict(
                SimpleNamespace(
                    seq_ix=11,
                    step_in_seq=step,
                    need_prediction=True,
                    state=np.full(width, value, np.float32),
                )
            )
        assert runtime.previous_step == 130
    with pytest.raises(ValueError):
        runtime.predict(
            SimpleNamespace(seq_ix=99, step_in_seq=1, need_prediction=False, state=features[0])
        )


@pytest.mark.parametrize("fault", ["shape", "dtype", "names", "count", "schema"])
def test_runtime_rejects_malformed_state_metadata(deployed, fault):
    # Arrange
    module, model, _, _, _ = deployed
    path = module.Path(module.__file__).parent / "deployment.json"
    metadata = json.loads(path.read_text())
    if model.model_kind == "gru":
        metadata["hidden_size"] = -1
    elif fault == "shape":
        metadata["states"][0]["shape"][0] = 2
    elif fault == "dtype":
        metadata["states"][0]["dtype"] = "float64"
    elif fault == "names":
        metadata["states"][0]["input"] = "unknown"
    elif fault == "count":
        metadata["states"].pop()
    else:
        metadata["feature_columns"] = list(reversed(metadata["feature_columns"]))
    path.write_text(json.dumps(metadata))

    # Act / Assert
    with pytest.raises(ValueError):
        module.PredictionModel()


@pytest.mark.parametrize("fault", ["shape", "dtype", "nonfinite"])
def test_runtime_rejects_invalid_returned_state(deployed, fault):
    # Arrange
    module, _, _, _, _ = deployed
    runtime = module.PredictionModel()
    session = runtime.session

    def run(*args):
        values = session.run(*args)
        if fault == "shape":
            values[1] = values[1].reshape(-1)
        elif fault == "dtype":
            values[1] = values[1].astype(np.float64)
        else:
            values[1].flat[0] = np.nan
        return values

    runtime.session = SimpleNamespace(run=run)

    # Act / Assert
    with pytest.raises(ValueError, match="state"):
        runtime.predict(
            SimpleNamespace(
                seq_ix=11, step_in_seq=0, need_prediction=False, state=np.zeros(112, np.float32)
            )
        )
    assert runtime.current_seq_ix is None
