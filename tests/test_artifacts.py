import numpy as np
import pytest
from omegaconf import OmegaConf

from hft.data.datasets import SequenceDataset
from hft.models.training import TrainingConfig


def test_save_load_roundtrip_and_failures(write_sequences, tmp_path):
    # Arrange
    from hft.models.artifacts import load_model
    from hft.models.gru import GRUModel

    data = SequenceDataset(write_sequences(ids=(11,)))
    model = GRUModel(hidden_size=2, num_layers=1).fit(
        data, training=TrainingConfig(chunk_length=10000)
    )
    path = tmp_path / "artifact"
    # Act
    model.save(path)
    loaded = load_model(path)
    x = next(iter(data)).features[0]
    # Assert
    np.testing.assert_array_equal(
        model.create_predictor().predict_step(x), loaded.create_predictor().predict_step(x)
    )
    with pytest.raises(FileExistsError):
        model.save(path)
    manifest_path = path / "metadata.yaml"
    original = OmegaConf.to_container(OmegaConf.load(manifest_path), resolve=True)
    for key, value in [
        ("format_version", 99),
        ("kind", "unknown"),
        ("feature_columns", []),
        ("weights", "../outside.pt"),
    ]:
        changed = {**original, key: value}
        OmegaConf.save(OmegaConf.create(changed), manifest_path)
        with pytest.raises(ValueError):
            load_model(path)
