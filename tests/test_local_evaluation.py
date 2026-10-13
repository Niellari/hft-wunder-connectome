import json

import numpy as np
import pytest


def test_fixed_three_way_split_and_selected_dataset(write_sequences, tmp_path):
    from hft.data import SequenceDataset
    from hft.evaluation.local import create_local_split, load_local_split

    path = write_sequences(ids=tuple(range(11, 21)))
    split_path = tmp_path / "split.json"
    split = create_local_split(
        path, split_path, seed=7, selection_fraction=0.2, holdout_fraction=0.2
    )
    assert set(split.train).isdisjoint(split.selection)
    assert set(split.train).isdisjoint(split.holdout)
    assert set(split.selection).isdisjoint(split.holdout)
    assert len(set(split.train) | set(split.selection) | set(split.holdout)) == 10
    assert load_local_split(split_path, path) == split
    observed = {batch.seq_ix for batch in SequenceDataset(path, sequence_ids=split.ids("holdout"))}
    assert observed == set(split.holdout)


def test_local_run_persists_reusable_per_batch_predictions(write_sequences, tmp_path):
    from hft.evaluation.local import create_local_split, evaluate_local_run
    from hft.models.base import PredictionBatch

    class PerfectModel:
        def predict(self, data):
            for batch in data:
                yield PredictionBatch(batch, batch.targets.copy())

    path = write_sequences(ids=tuple(range(11, 21)), scored=False)
    split = create_local_split(
        path, tmp_path / "split.json", selection_fraction=0.2, holdout_fraction=0.2
    )
    report = evaluate_local_run(
        PerfectModel(),
        path,
        split,
        role="holdout",
        output_dir=tmp_path / "run",
        model_metadata={"kind": "test"},
    )
    assert report["weighted_pearson"] == pytest.approx(1.0)
    assert report["evaluation_kind"] == "local_need_prediction_all_rows"
    assert report["selected_rows"] == len(split.holdout) * 19_901
    manifest = json.loads((tmp_path / "run" / "manifest.json").read_text())
    assert manifest["role"] == "holdout"
    stored = np.load(tmp_path / "run" / "predictions" / f"seq_{split.holdout[0]}.npz")
    assert stored["targets"].shape == stored["predictions"].shape == (19_901, 2)


def test_callback_adapter_and_benchmark_observe_warmup_and_resets(write_sequences):
    from hft.data import SequenceDataset
    from hft.evaluation import CallbackModel, benchmark_callback

    class Callback:
        def __init__(self):
            self.seq_ix = None
            self.calls = 0

        def predict(self, point):
            if point.seq_ix != self.seq_ix:
                assert point.step_in_seq == 0
                self.seq_ix, self.calls = point.seq_ix, 0
            self.calls += 1
            return (
                None
                if not point.need_prediction
                else np.array([self.calls, -self.calls], np.float32)
            )

    data = SequenceDataset(write_sequences(ids=(11,)))
    output = next(CallbackModel(Callback).predict(data))
    np.testing.assert_array_equal(output.predictions[99], [100, -100])
    timing = benchmark_callback(
        Callback, SequenceDataset(write_sequences(ids=(22,))), expected_test_batches=2
    )
    assert timing["batches"] == 1
    assert timing["steps"] == 20_000
