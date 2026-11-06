import numpy as np


def test_shared_predict_checks_named_schema(write_sequences):
    # Arrange
    from dataclasses import replace

    import pytest
    from test_training_monitoring import full_batch_model_type

    from hft.data import SequenceDataset
    from hft.utils import FEATURE_COLUMNS

    batch = next(iter(SequenceDataset(write_sequences(ids=(11,)))))
    batch = replace(batch, feature_columns=tuple(reversed(FEATURE_COLUMNS)))
    model = full_batch_model_type()()
    model.fitted = True
    model.feature_columns = tuple(FEATURE_COLUMNS)

    # Act / Assert
    with pytest.raises(ValueError, match="feature"):
        next(model.predict([batch]))


def test_sequence_resets_and_warmup_processed(write_sequences):
    from hft.data.datasets import SequenceDataset
    from hft.models.base import BaseModel, BasePredictor

    class Counter(BasePredictor):
        def reset(self):
            self.step = 0

        def predict_step(self, features):
            assert features.shape == (112,)
            self.step += 1
            return np.array([self.step, -self.step], np.float32)

    class Model(BaseModel):
        def create_predictor(self):
            return Counter()

        def fit(self, train_data, *, val_data=None, training=None):
            return self

        def save(self, path):
            pass

        @classmethod
        def load(cls, path):
            return cls()

    result = list(Model().predict(SequenceDataset(write_sequences())))
    assert len(result) == 2
    for batch in result:
        assert batch.predictions.shape == (20_000, 2)
        assert batch.predictions.dtype == np.float32
        np.testing.assert_array_equal(batch.predictions[99], [100, -100])
        np.testing.assert_array_equal(batch.predictions[-1], [20_000, -20_000])
