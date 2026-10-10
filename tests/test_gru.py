import numpy as np
import pytest
import torch


@pytest.mark.parametrize("layers", [1, 2])
def test_network_and_step_predictions_match(layers):
    from hft.models.gru import GRUNetwork, GRUPredictor

    torch.manual_seed(42)
    network = GRUNetwork(hidden_size=4, num_layers=layers).eval()
    x = np.random.default_rng(42).normal(size=(120, 112)).astype(np.float32)
    with torch.no_grad():
        expected, _ = network(torch.from_numpy(x[None]), torch.zeros(layers, 1, 4))
    predictor = GRUPredictor(network)
    actual = np.stack([predictor.predict_step(row) for row in x])
    np.testing.assert_allclose(actual, expected[0].numpy(), rtol=1e-4, atol=1e-5)
    predictor.reset()
    independent = GRUPredictor(network)
    np.testing.assert_array_equal(predictor.predict_step(x[0]), independent.predict_step(x[0]))
    with pytest.raises(ValueError):
        predictor.predict_step(np.zeros(111))


def test_unfitted_model_rejects_prediction():
    from hft.models.gru import GRUModel

    with pytest.raises(ValueError, match="fit|load"):
        GRUModel().create_predictor()
