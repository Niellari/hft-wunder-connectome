import json

import numpy as np
import pytest

from hft.data.datasets import SequenceDataset
from hft.models.training import TrainingConfig


def test_save_load_roundtrip_and_failures(write_sequences, tmp_path):
    from hft.models.artifacts import load_model
    from hft.models.gru import GRUModel

    data = SequenceDataset(write_sequences(ids=(11,)))
    model = GRUModel(hidden_size=2, num_layers=1).fit(
        data, training=TrainingConfig(chunk_length=10000)
    )
    path = tmp_path / "artifact"
    model.save(path)
    loaded = load_model(path)
    x = next(iter(data)).features[0]
    np.testing.assert_array_equal(
        model.create_predictor().predict_step(x), loaded.create_predictor().predict_step(x)
    )
    with pytest.raises(FileExistsError):
        model.save(path)
    manifest_path = path / "manifest.json"
    original = json.loads(manifest_path.read_text())
    for key, value in [
        ("format_version", 99),
        ("kind", "unknown"),
        ("feature_columns", []),
        ("weights", "../outside.pt"),
    ]:
        changed = {**original, key: value}
        manifest_path.write_text(json.dumps(changed))
        with pytest.raises(ValueError):
            load_model(path)
