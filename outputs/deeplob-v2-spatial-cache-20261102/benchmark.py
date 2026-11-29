"""Sequential paired full-callback benchmark and isolated-process RSS probes."""

import argparse
import gc
import importlib.util
import json
import os
from pathlib import Path
import resource
from statistics import median
import subprocess
import sys
from time import perf_counter

import numpy as np

from hft.utils import DataPoint


ROOT = Path(__file__).resolve().parent
MANIFEST = json.loads((ROOT / 'manifest.json').read_text()) if (ROOT / 'manifest.json').exists() else {}
MODULES = {}


def load(name):
    if name not in MODULES:
        spec = importlib.util.spec_from_file_location('experiment_' + name, ROOT / name / 'solution.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        MODULES[name] = module
    return MODULES[name].PredictionModel()


def rss_bytes():
    for line in Path('/proc/self/status').read_text().splitlines():
        if line.startswith('VmRSS:'):
            return int(line.split()[1]) * 1024
    raise RuntimeError('RSS unavailable')


def owned_arrays(callback):
    roots = {}
    def visit(value):
        if isinstance(value, np.ndarray):
            while isinstance(value.base, np.ndarray):
                value = value.base
            roots[id(value)] = value.nbytes
        elif isinstance(value, (list, tuple)):
            for part in value:
                visit(part)
    for value in vars(callback).values():
        visit(value)
    return sum(roots.values())


def warm(callback, features):
    for step, row in enumerate(features[0, :1000]):
        callback.predict(DataPoint(-999, step, step >= 99, row))


def run(callback, features, ids):
    outputs = np.full((len(features), len(features[0]), 2), np.nan, dtype=np.float32)
    start = perf_counter()
    for batch, seq in enumerate(ids):
        for step, row in enumerate(features[batch]):
            value = callback.predict(DataPoint(seq, step, step >= 99, row))
            if step < 99:
                if value is not None:
                    raise ValueError('Warm-up returned prediction')
            else:
                outputs[batch, step] = value
    elapsed = perf_counter() - start
    return elapsed, outputs


def assert_parity(actual, expected):
    np.testing.assert_allclose(actual[:, 99:], expected[:, 99:], rtol=1e-4, atol=1e-5)
    return float(np.max(np.abs(actual[:, 99:] - expected[:, 99:])))


def invalid_checks(callback, row):
    before = (callback.current_seq_ix, callback.previous_step)
    bad = row.copy()
    bad[0] = np.nan
    try:
        callback.predict(DataPoint(777777, 0, False, bad))
    except ValueError:
        pass
    else:
        raise AssertionError('Nonfinite input accepted')
    assert (callback.current_seq_ix, callback.previous_step) == before
    try:
        callback.predict(DataPoint(777777, 1, False, row))
    except ValueError:
        pass
    else:
        raise AssertionError('New batch at nonzero step accepted')
    assert (callback.current_seq_ix, callback.previous_step) == before


def worker(mode, name):
    features = np.load(ROOT / 'features.npy', allow_pickle=False)
    ids = MANIFEST['seq_ids']
    if mode == 'screen':
        features = features[:, :256]
        baseline = load('baseline')
        _, expected = run(baseline, features, ids)
        callback = load(name)
        elapsed, actual = run(callback, features, ids)
        error = assert_parity(actual, expected)
        invalid_checks(callback, features[0, 0])
        return dict(variant=name, mode=mode, passed=True, max_absolute_error=error, seconds=elapsed)
    if mode == 'memory':
        # Import the extension before recording constructor allocations, identically
        # across processes. The measured increment includes session and warm-up.
        import onnxruntime  # noqa: F401
        gc.collect()
        before = rss_bytes()
        start = perf_counter()
        callback = load(name)
        init_seconds = perf_counter() - start
        warm(callback, features)
        elapsed, actual = run(callback, features, ids)
        after = rss_bytes()
        expected_path = ROOT / 'baseline_predictions.npy'
        if name == 'baseline':
            np.save(expected_path, actual, allow_pickle=False)
            error = 0.0
        else:
            error = assert_parity(actual, np.load(expected_path, allow_pickle=False))
        invalid_checks(callback, features[0, 0])
        return dict(
            variant=name, mode=mode, passed=True, max_absolute_error=error,
            full_pass_seconds=elapsed, init_seconds=init_seconds,
            rss_before_bytes=before, rss_after_bytes=after,
            session_warm_rss_increment_bytes=after-before,
            peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
            callback_numpy_buffer_bytes=owned_arrays(callback),
        )
    if mode == 'pairs':
        baseline = load('baseline')
        candidate = load(name)
        pairs = []
        for repeat in range(5):
            # The warm-up batch differs from every measured batch, exercising reset.
            warm(baseline, features)
            warm(candidate, features)
            order = [('baseline', baseline), (name, candidate)]
            if repeat % 2:
                order.reverse()
            elapsed, predictions = {}, {}
            for label, callback in order:
                seconds, values = run(callback, features, ids)
                elapsed[label] = seconds
                predictions[label] = values
            error = assert_parity(predictions[name], predictions['baseline'])
            item = dict(
                repeat=repeat+1, order=[label for label, _ in order],
                baseline_seconds=elapsed['baseline'], candidate_seconds=elapsed[name],
                ratio=elapsed[name]/elapsed['baseline'], max_absolute_error=error,
            )
            pairs.append(item)
            print(json.dumps(dict(progress=name, **item)), flush=True)
            (ROOT / (name+'_pairs_partial.json')).write_text(json.dumps(pairs, indent=2))
        ratios = [p['ratio'] for p in pairs]
        return dict(
            variant=name, mode=mode, passed=True, pairs=pairs,
            median_ratio=median(ratios), median_time_reduction_pct=100*(1-median(ratios)),
            min_ratio=min(ratios), max_ratio=max(ratios),
            baseline_median_us_per_event=median(p['baseline_seconds'] for p in pairs)/100000*1e6,
            candidate_median_us_per_event=median(p['candidate_seconds'] for p in pairs)/100000*1e6,
        )
    raise ValueError(mode)


def orchestrate(mode):
    results = []
    names = MANIFEST['variants'] if mode != 'pairs' else MANIFEST['variants'][1:]
    for name in names:
        result_path = ROOT / (name+'_'+mode+'.json')
        command = [sys.executable, '-B', str(Path(__file__)), '--mode', mode,
                   '--variant', name, '--result', str(result_path)]
        print('Starting', mode, name, flush=True)
        completed = subprocess.run(command)
        if completed.returncode:
            print('FAILED', mode, name, flush=True)
            raise SystemExit(completed.returncode)
        result = json.loads(result_path.read_text())
        results.append(result)
        print(json.dumps(result), flush=True)
    (ROOT / (mode+'_results.json')).write_text(json.dumps(results, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['screen', 'memory', 'pairs'], required=True)
    parser.add_argument('--variant')
    parser.add_argument('--result', type=Path)
    args = parser.parse_args()
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    if args.variant:
        result = worker(args.mode, args.variant)
        args.result.write_text(json.dumps(result, indent=2))
    else:
        orchestrate(args.mode)


if __name__ == '__main__':
    main()
