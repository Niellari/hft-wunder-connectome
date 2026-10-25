import numpy as np
import pytest
from omegaconf import OmegaConf

from hft.data.datasets import SequenceDataset
from hft.models.training import TrainingConfig


def test_feature_schema_artifact_roundtrip(write_sequences, tmp_path):
    # Arrange
    from hft.models import GRUModel, load_model
    from hft.utils import FEATURE_COLUMNS

    columns = tuple(FEATURE_COLUMNS[:7])
    data = SequenceDataset(write_sequences(ids=(11,)), feature_columns=columns)
    model = GRUModel(hidden_size=2, num_layers=1, input_size=7).fit(
        data, training=TrainingConfig(chunk_length=10000, log_every_sequences=0)
    )
    path = tmp_path / "features"

    # Act
    model.save(path)
    loaded = load_model(path)

    # Assert
    assert loaded.input_size == 7
    assert loaded.feature_columns == columns
    assert set(p.name for p in path.iterdir()) == {"metadata.yaml", "weights.pt"}
    features = next(iter(data)).features[0]
    np.testing.assert_array_equal(
        model.create_predictor().predict_step(features),
        loaded.create_predictor().predict_step(features),
    )


def test_old_artifact_is_rejected(tmp_path):
    # Arrange
    import torch

    from hft.models import GRUModel, load_model
    from hft.utils import FEATURE_COLUMNS, TARGET_COLUMNS

    model = GRUModel(hidden_size=2, num_layers=1)
    metadata = dict(
        format_version=2,
        kind="gru",
        architecture=model.architecture,
        feature_columns=FEATURE_COLUMNS,
        target_columns=list(TARGET_COLUMNS),
        weights="weights.pt",
        resolved_config={},
    )
    OmegaConf.save(OmegaConf.create(metadata), tmp_path / "metadata.yaml")
    torch.save({"current": model.network.state_dict()}, tmp_path / "weights.pt")

    # Act / Assert
    with pytest.raises(ValueError, match="unsupported"):
        load_model(tmp_path)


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
        ("input_schema", {"input_size": 7, "feature_columns": []}),
        ("weights", "../outside.pt"),
    ]:
        changed = {**original, key: value}
        OmegaConf.save(OmegaConf.create(changed), manifest_path)
        with pytest.raises(ValueError):
            load_model(path)


def test_ordinary_artifact_preserves_all_public_histories(tmp_path):
    # Arrange
    from hft.models import GRUModel, load_model
    from hft.models.training import EpochRecord

    model = GRUModel(hidden_size=2, num_layers=1)
    model.fitted = True
    model.history = [EpochRecord(1, 0.25, {"weighted_pearson": 0.3}, 2)]
    model.train_history = [{"epoch": 1, "statistics": {"updates": 2}}]
    model.validation_history = [{"epoch": 1, "weighted_pearson": 0.3}]
    path = tmp_path / "histories"

    # Act
    model.save(path)
    loaded = load_model(path)

    # Assert
    assert loaded.history == model.history
    assert loaded.train_history == model.train_history
    assert loaded.validation_history == model.validation_history


def test_save_rejects_nonfinite_current_weights_before_publishing(tmp_path):
    # Arrange
    import torch

    from hft.models import GRUModel

    model = GRUModel(hidden_size=2, num_layers=1)
    model.fitted = True
    with torch.no_grad():
        next(model.network.parameters()).flatten()[0] = float("nan")
    path = tmp_path / "nonfinite"

    # Act / Assert
    with pytest.raises(ValueError, match="nonfinite"):
        model.save(path)
    assert not path.exists()
