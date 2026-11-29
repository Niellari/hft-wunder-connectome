import importlib.util
import zipfile
from types import SimpleNamespace

import numpy as np
import pytest

from hft.data import SequenceDataset
from hft.models import GRUModel, TrainingConfig


def test_independent_archive_and_state_errors(write_sequences, tmp_path):
    from hft.submission.builder import build_submission

    model = GRUModel(hidden_size=2, num_layers=1).fit(
        SequenceDataset(write_sequences(ids=(11,))), training=TrainingConfig(chunk_length=1000)
    )
    artifact = tmp_path / "artifact with spaces"
    model.save(artifact)
    output = tmp_path / "submission with spaces.zip"
    report = build_submission(artifact, output, project_root=tmp_path)
    assert report["size_bytes"] <= 20_000_000
    assert report["isolated_check"] is True
    extracted = tmp_path / "extracted"
    with zipfile.ZipFile(output) as archive:
        assert set(archive.namelist()) == {"solution.py", "model.onnx", "deployment.json"}
        archive.extractall(extracted)
    spec = importlib.util.spec_from_file_location("candidate_solution", extracted / "solution.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    callback = module.PredictionModel()
    point = SimpleNamespace(
        seq_ix=11, step_in_seq=0, need_prediction=False, state=np.zeros(112, np.float32)
    )
    assert callback.predict(point) is None
    point.step_in_seq = 2
    with pytest.raises(ValueError):
        callback.predict(point)
    assert callback.previous_step == 0
    point.step_in_seq = 1
    point.state[0] = np.nan
    with pytest.raises(ValueError):
        callback.predict(point)
    assert callback.previous_step == 0
    point.state[0] = 0
    assert callback.predict(point) is None
    with pytest.raises(FileExistsError):
        build_submission(artifact, output, project_root=tmp_path)


def test_existing_zip_keeps_contents(tmp_path):
    from hft.submission.builder import build_submission

    output = tmp_path / "existing.zip"
    output.write_bytes(b"user data")
    with pytest.raises(FileExistsError):
        build_submission(tmp_path / "missing artifact", output, project_root=tmp_path)
    assert output.read_bytes() == b"user data"
