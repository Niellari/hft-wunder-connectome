import numpy as np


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


def test_gru_chunked_predictions_match_stepwise_causal_predictor(write_sequences):
    from hft.data.datasets import SequenceDataset
    from hft.models import GRUModel, TrainingConfig

    data = SequenceDataset(write_sequences(ids=(11, 22)))
    model = GRUModel(hidden_size=2, num_layers=1).fit(
        SequenceDataset(write_sequences("train.parquet", ids=(33,))),
        training=TrainingConfig(chunk_length=1_000),
    )
    chunked = list(model.predict(data))
    for output in chunked:
        stepwise = model.create_predictor()
        values = np.stack([stepwise.predict_step(row) for row in output.sequence.features])
        np.testing.assert_allclose(output.predictions, values, rtol=1e-5, atol=1e-6)
