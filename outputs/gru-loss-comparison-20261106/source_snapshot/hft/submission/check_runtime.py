"""Standalone subprocess check; deliberately does not import hft."""

import importlib.util
import json
import sys
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np


def main():
    root = Path(sys.argv[1]).resolve()
    spec = importlib.util.spec_from_file_location("submission_solution", root / "solution.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    states = np.load(root / "probe.npy", allow_pickle=False)
    repeats = []
    start = perf_counter()
    for _ in range(2):
        callback = module.PredictionModel()
        values = []
        for seq in (11, 22):
            for step, state in enumerate(states):
                value = callback.predict(
                    SimpleNamespace(
                        seq_ix=seq, step_in_seq=step, need_prediction=step >= 99, state=state
                    )
                )
                if step < 99:
                    if value is not None:
                        raise ValueError("warm-up must return None")
                elif value is None or value.shape != (2,) or value.dtype != np.float32:
                    raise ValueError("invalid callback output")
                else:
                    values.append(value)
        repeats.append(np.asarray(values))
    np.testing.assert_array_equal(repeats[0], repeats[1])
    half = len(repeats[0]) // 2
    np.testing.assert_array_equal(repeats[0][:half], repeats[0][half:])
    if any(name in sys.modules for name in ("hft", "xgboost", "torch")):
        raise ValueError("submission unexpectedly imported hft")
    np.save(root / "actual.npy", repeats[0], allow_pickle=False)
    (root / "timing.json").write_text(
        json.dumps({"elapsed_seconds": perf_counter() - start, "processed_steps": len(states) * 4}),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
