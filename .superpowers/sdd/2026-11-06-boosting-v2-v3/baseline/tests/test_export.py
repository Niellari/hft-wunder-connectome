from functools import cache

import numpy as np
import onnxruntime as ort
import pytest
import torch

from hft.data import SequenceDataset
from hft.models import GRUModel, TrainingConfig


@cache
def transformed_model_type():
    from hft.models.gru import GRUNetwork

    class Network(GRUNetwork):
        def __init__(self, input_size, hidden_size, num_layers, dropout):
            super().__init__(hidden_size, num_layers, dropout, input_size + 2)
            self.input_size = input_size

        def forward(self, features, state):
            derived = torch.cat(
                (features, features[..., :1].square(), features[..., :1] * features[..., 1:2]),
                dim=-1,
            )
            return super().forward(derived, state)

    class TransformedModel(GRUModel):
        model_kind = "test_transformed_gru"

        def __init__(self, input_size=7, hidden_size=2, num_layers=1, dropout=0.0, output_size=2):
            super().__init__(hidden_size, num_layers, dropout, input_size, output_size)
            self.network = Network(input_size, hidden_size, num_layers, dropout)

    return TransformedModel


def test_submission_with_internal_feature_transform(write_sequences, tmp_path):
    # Arrange
    from hft.submission.builder import build_submission
    from hft.utils import FEATURE_COLUMNS

    data = SequenceDataset(write_sequences(ids=(11,)), feature_columns=FEATURE_COLUMNS[:7])
    model = transformed_model_type()().fit(
        data, training=TrainingConfig(chunk_length=10000, log_every_sequences=0)
    )
    artifact = tmp_path / "artifact"
    model.save(artifact)

    # Act
    report = build_submission(artifact, tmp_path / "submission.zip", project_root=tmp_path)

    # Assert
    assert model.network.gru.input_size == 9
    assert model.input_size == 7
    assert report["isolated_check"]
    assert report["max_absolute_error"] < 1e-4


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
