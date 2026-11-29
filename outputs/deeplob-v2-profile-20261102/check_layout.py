"""Test one profile-derived hypothesis without changing production code."""

from collections import Counter
import json
import os
from statistics import median

import numpy as np
import onnx
import onnxruntime as ort

import profile_v2 as experiment


def candidate():
    """Disable only the named optimizer, retaining all other session settings."""
    factory = ort.InferenceSession
    options_factory = ort.SessionOptions

    def session(*args, **kwargs):
        kwargs["disabled_optimizers"] = {str(experiment.CONFIG.disabled_optimizer)}
        return factory(*args, **kwargs)

    def options():
        value = options_factory()
        value.optimized_model_filepath = str(experiment.ROOT / "without_nchwc.onnx")
        return value

    ort.InferenceSession, ort.SessionOptions = session, options
    try:
        return experiment.load_callback()
    finally:
        ort.InferenceSession, ort.SessionOptions = factory, options_factory


def main():
    """Alternate baseline/candidate order across five complete paired passes."""
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    features = np.load(experiment.SOURCE / "features.npy", allow_pickle=False)
    ids = json.loads((experiment.SOURCE / "manifest.json").read_text())["seq_ids"]
    baseline, changed = experiment.load_callback(), candidate()
    counts = {}
    for label, filename in (("original", "optimized.onnx"), ("candidate", "without_nchwc.onnx")):
        model = onnx.load(experiment.ROOT / filename)
        counts[label] = dict(Counter(node.op_type for node in model.graph.node))
    assert counts["original"].get("ReorderInput", 0) > 0
    assert counts["candidate"].get("ReorderInput", 0) == 0
    assert counts["candidate"].get("ReorderOutput", 0) == 0
    pairs = []
    for repeat in range(int(experiment.CONFIG.repeats)):
        experiment.warm(baseline, features)
        experiment.warm(changed, features)
        order = [("baseline", baseline), ("candidate", changed)]
        if repeat % 2:
            order.reverse()
        times, outputs = {}, {}
        for name, callback in order:
            times[name], outputs[name] = experiment.run(callback, features, ids)
        np.testing.assert_allclose(
            outputs["candidate"][:, 99:], outputs["baseline"][:, 99:], rtol=1e-4, atol=1e-5
        )
        error = float(np.max(np.abs(outputs["candidate"][:, 99:] - outputs["baseline"][:, 99:])))
        pair = dict(
            repeat=repeat + 1, order=[name for name, _ in order],
            baseline_seconds=times["baseline"], candidate_seconds=times["candidate"],
            time_reduction_pct=100 * (1 - times["candidate"] / times["baseline"]),
            max_absolute_error=error,
        )
        pairs.append(pair)
        (experiment.ROOT / "layout_partial.json").write_text(json.dumps(pairs, indent=2))
        print(json.dumps(pair), flush=True)
    result = dict(
        hypothesis="Per-event NCHWc layout transformations cost more than they save",
        disabled_optimizer=str(experiment.CONFIG.disabled_optimizer),
        optimized_graph_operator_counts=counts,
        events_per_pass=100000, full_batches=5, repeats=len(pairs), pairs=pairs,
        baseline_median_us_per_event=median(p["baseline_seconds"] for p in pairs) * 10,
        candidate_median_us_per_event=median(p["candidate_seconds"] for p in pairs) * 10,
        paired_median_time_reduction_pct=median(p["time_reduction_pct"] for p in pairs),
        reduction_range_pct=[min(p["time_reduction_pct"] for p in pairs),
                             max(p["time_reduction_pct"] for p in pairs)],
        max_absolute_error=max(p["max_absolute_error"] for p in pairs),
        limitations=(
            "Same local CPU, environment, synthetic-trained weights as profiling experiment"
        ),
    )
    (experiment.ROOT / "layout_results.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
