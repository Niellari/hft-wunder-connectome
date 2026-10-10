import numpy as np
import onnxruntime as ort
import pytest
import torch

from hft.data import SequenceDataset
from hft.models import GRUModel, TrainingConfig


@pytest.mark.parametrize("layers", [1, 2])
def test_onnx_step_and_state_match_pytorch(write_sequences, tmp_path, layers):
    from hft.submission.export import export_gru

    model = GRUModel(hidden_size=4, num_layers=layers).fit(
        SequenceDataset(write_sequences(ids=(11,))), training=TrainingConfig(chunk_length=1000)
    )
    path = export_gru(model, tmp_path / "model.onnx")
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    assert [v.name for v in session.get_inputs()] == ["features", "hidden"]
    assert [v.name for v in session.get_outputs()] == ["prediction", "next_hidden"]
    hidden = np.zeros((layers, 1, 4), np.float32)
    expected_hidden = torch.from_numpy(hidden.copy())
    for state in np.random.default_rng(42).normal(size=(10, 112)).astype(np.float32):
        features = state.reshape(1, 1, 112)
        actual, hidden = session.run(None, {"features": features, "hidden": hidden})
        with torch.no_grad():
            expected, expected_hidden = model.network(torch.from_numpy(features), expected_hidden)
        np.testing.assert_allclose(actual, expected.numpy(), rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose(hidden, expected_hidden.numpy(), rtol=1e-4, atol=1e-5)
