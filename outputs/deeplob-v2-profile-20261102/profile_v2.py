"""Measure the original callback and collect separate diagnostic profiles."""

import cProfile
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import pstats
from statistics import median
from time import perf_counter

import numpy as np
from omegaconf import OmegaConf
import onnxruntime as ort

from hft.utils import DataPoint


ROOT = Path(__file__).resolve().parent
CONFIG = OmegaConf.load(ROOT / "config.yaml")
SOURCE = (ROOT / CONFIG.source_dir).resolve()


class TimedSession:
    """Accumulate time around the unchanged native ORT call."""

    def __init__(self, session):
        self.session = session
        self.seconds = 0.0
        self.calls = 0

    def run_with_iobinding(self, binding):
        start = perf_counter()
        result = self.session.run_with_iobinding(binding)
        self.seconds += perf_counter() - start
        self.calls += 1
        return result


def load_callback(profile=False):
    """Load identical source, optionally enabling native diagnostic profiling."""
    spec = importlib.util.spec_from_file_location("original_v2", SOURCE / "baseline/solution.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    factory = ort.SessionOptions

    def options():
        result = factory()
        result.enable_profiling = True
        result.profile_file_prefix = str(ROOT / "ort_profile")
        result.optimized_model_filepath = str(ROOT / "optimized.onnx")
        return result

    if profile:
        ort.SessionOptions = options
    try:
        return module.PredictionModel()
    finally:
        ort.SessionOptions = factory


def warm(callback, features):
    """Warm up using a batch identifier distinct from measured batches."""
    for step, row in enumerate(features[0, : CONFIG.warmup_events]):
        callback.predict(DataPoint(-999, step, step >= 99, row))


def run(callback, features, ids):
    """Time DataPoint construction, predict and output storage together."""
    output = np.full((*features.shape[:2], 2), np.nan, dtype=np.float32)
    start = perf_counter()
    for batch, seq in enumerate(ids):
        for step, row in enumerate(features[batch]):
            value = callback.predict(DataPoint(seq, step, step >= 99, row))
            if step >= 99:
                output[batch, step] = value
            elif value is not None:
                raise AssertionError("Unexpected warm-up prediction")
    return perf_counter() - start, output


def check(actual, expected):
    """Require bit-identical predictions including warm-up NaNs."""
    np.testing.assert_array_equal(actual, expected)


def node_profile(features, ids, expected):
    """Profile sampled events separately from ordinary latency measurements."""
    callback = load_callback(profile=True)
    count = int(CONFIG.profile_steps_per_batch)
    elapsed, output = run(callback, features[:, :count], ids)
    path = Path(callback.session.end_profiling())
    check(output, expected[:, :count])
    events = json.loads(path.read_text())
    operators, nodes = {}, {}
    for event in events:
        if event.get("cat") != "Node" or not event["name"].endswith("_kernel_time"):
            continue
        operator = event["args"]["op_name"]
        for mapping, key in ((operators, operator), (nodes, event["name"])):
            entry = mapping.setdefault(key, dict(calls=0, total_us=0.0, operator=operator))
            entry["calls"] += 1
            entry["total_us"] += event["dur"]
    total = sum(value["total_us"] for value in operators.values())
    sampled_events = len(ids) * count
    for mapping in (operators, nodes):
        for value in mapping.values():
            value["share_of_node_time_pct"] = 100 * value["total_us"] / total
            value["us_per_event"] = value["total_us"] / sampled_events
    model_events = [event for event in events if event["name"] == "model_run"]
    assert len(model_events) == sampled_events
    return dict(
        events=sampled_events,
        sampling="First 512 events of each of the same five real batches, reset at each batch",
        profiled_wall_seconds=elapsed,
        trace=str(path),
        trace_bytes=path.stat().st_size,
        model_run_us_per_event=sum(event["dur"] for event in model_events) / sampled_events,
        summed_node_us_per_event=total / sampled_events,
        operators=dict(sorted(operators.items(), key=lambda item: -item[1]["total_us"])),
        nodes=dict(sorted(nodes.items(), key=lambda item: -item[1]["total_us"])),
        output_bit_identical=True,
    )


def main():
    """Run ordinary timings before enabling any diagnostic profiler."""
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    features = np.load(SOURCE / "features.npy", allow_pickle=False)
    expected = np.load(SOURCE / "baseline_predictions.npy", allow_pickle=False)
    manifest = json.loads((SOURCE / "manifest.json").read_text())
    ids = manifest["seq_ids"]
    assert features.shape == (5, 20000, 112)
    ordinary, timed = load_callback(), load_callback()
    timer = TimedSession(timed.session)
    timed.session = timer
    pairs = []
    for repeat in range(int(CONFIG.repeats)):
        warm(ordinary, features)
        warm(timed, features)
        timer.seconds, timer.calls = 0.0, 0
        order = [("ordinary", ordinary), ("instrumented", timed)]
        if repeat % 2:
            order.reverse()
        times = {}
        for name, callback in order:
            seconds, output = run(callback, features, ids)
            check(output, expected)
            times[name] = seconds
        assert timer.calls == 100000
        item = dict(
            repeat=repeat + 1,
            order=[name for name, _ in order],
            ordinary_seconds=times["ordinary"],
            instrumented_seconds=times["instrumented"],
            ort_seconds=timer.seconds,
            outside_ort_seconds=times["instrumented"] - timer.seconds,
            ort_share_pct=100 * timer.seconds / times["instrumented"],
        )
        pairs.append(item)
        (ROOT / "timings_partial.json").write_text(json.dumps(pairs, indent=2))
        print(json.dumps(item), flush=True)

    callback = load_callback()
    warm(callback, features)
    profiler = cProfile.Profile()
    profiler.enable()
    profiled_seconds, output = run(callback, features, ids)
    profiler.disable()
    check(output, expected)
    profiler.dump_stats(str(ROOT / "python_profile.pstats"))
    stats = pstats.Stats(profiler)
    functions = []
    for (filename, line, name), (primitive, calls, own, cumulative, _) in stats.stats.items():
        functions.append(dict(
            file=filename, line=line, function=name, primitive_calls=primitive,
            calls=calls, self_seconds=own, cumulative_seconds=cumulative,
        ))
    functions.sort(key=lambda entry: -entry["self_seconds"])
    native = node_profile(features, ids, expected)
    result = dict(
        protocol=dict(
            full_batches=5, events_per_pass=100000, paired_repeats=int(CONFIG.repeats),
            logical_cpus=sorted(os.sched_getaffinity(0)), ort_threads=1,
            runtime_sha256=hashlib.sha256(
                (SOURCE / "baseline/solution.py").read_bytes()
            ).hexdigest(),
            onnx_sha256=hashlib.sha256((SOURCE / "baseline/model.onnx").read_bytes()).hexdigest(),
            manifest=manifest,
        ),
        pairs=pairs,
        ordinary_median_us_per_event=median(item["ordinary_seconds"] for item in pairs) * 10,
        instrumented_median_us_per_event=median(
            item["instrumented_seconds"] for item in pairs
        ) * 10,
        ort_median_us_per_event=median(item["ort_seconds"] for item in pairs) * 10,
        outside_ort_median_us_per_event=median(item["outside_ort_seconds"] for item in pairs) * 10,
        ort_median_share_pct=median(item["ort_share_pct"] for item in pairs),
        python_profile=dict(wall_seconds=profiled_seconds, functions=functions),
        native_profile=native,
        all_predictions_bit_identical=True,
        limitations=[
            "Local Ryzen 5 5600H, not competition EPYC; Python 3.14, not submission Python 3.11",
            "Real inputs, fixed synthetic-trained weights; no quality evaluation",
            "Native node durations include profiling overhead; not ordinary inference latency",
            "cProfile durations include profiler overhead; not ordinary inference latency",
            "TimedSession adds timer/counter overhead; paired ordinary runs quantify disturbance",
        ],
    )
    (ROOT / "results.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({key: value for key, value in result.items() if "median" in key}), flush=True)
    print(json.dumps(native["operators"], indent=2), flush=True)


if __name__ == "__main__":
    main()
