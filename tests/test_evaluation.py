import numpy as np
import pytest

from hft.utils import weighted_pearson


def test_global_metric_matches_reference(write_sequences):
    from hft.data.datasets import SequenceDataset
    from hft.evaluation.evaluator import evaluate
    from hft.models.base import PredictionBatch

    batches = list(SequenceDataset(write_sequences()))
    rng = np.random.default_rng(42)
    predictions = [
        b.targets + rng.normal(0, 1, b.targets.shape).astype(np.float32) for b in batches
    ]

    class Model:
        def predict(self, data):
            for b, p in zip(data, predictions, strict=True):
                yield PredictionBatch(b, p)

    report = evaluate(Model(), batches, split="valid")
    masks = [b.is_scored & b.need_prediction for b in batches]
    y = np.concatenate([b.targets[m] for b, m in zip(batches, masks, strict=True)])
    p = np.concatenate([v[m] for v, m in zip(predictions, masks, strict=True)])
    expected = [weighted_pearson(y[:, i], p[:, i]) for i in range(2)]
    np.testing.assert_allclose([report["t0"], report["t1"]], expected, atol=1e-12)
    assert report["blocks"] == 2
    assert report["weighted_pearson"] == pytest.approx(np.mean(expected), abs=1e-12)


@pytest.mark.parametrize("fault", ["mask", "empty", "invalid_unscored", "stream"])
def test_evaluation_errors(write_sequences, fault):
    from hft.data.datasets import SequenceDataset
    from hft.evaluation.evaluator import evaluate
    from hft.models.base import PredictionBatch

    batches = list(SequenceDataset(write_sequences(scored=fault != "mask")))

    class Model:
        def predict(self, data):
            for b in data:
                p = b.targets.copy()
                if fault == "invalid_unscored":
                    p[100] = np.nan
                if fault == "empty":
                    b.is_scored[:] = False
                yield PredictionBatch(b, p)
                if fault == "stream":
                    raise ValueError("failed input stream")

    with pytest.raises(ValueError):
        evaluate(Model(), batches, split="valid")
    if fault == "mask":
        result = evaluate(Model(), batches, split="train", scoring_policy="need_prediction")
        assert result["selected_rows"] == 39_802
