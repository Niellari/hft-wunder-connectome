"""Small deterministic checks for Wave 4 causal feature primitives."""
from __future__ import annotations

import numpy as np

from participants.bogdan.research.hft_micro.wave4_features import P, _signature, t06


def parameters() -> P:
    return P(
        np.zeros(112, np.float32), np.ones(112, np.float32),
        np.array([[-.5] * 8, [-.1] * 8, [.1] * 8, [.5] * 8], np.float32),
        np.zeros((64, 9), np.float32), np.zeros((64, 3), np.int8),
        np.zeros(64, np.float32), np.zeros((4, 64), np.float32),
        np.zeros(64, np.float32), np.zeros((8, 16, 4), np.float32),
        np.zeros((8, 32, 4), np.float32), np.arange(4, dtype=np.int8),
    )


def naive_t06_channel(values: np.ndarray, window: int, cuts: np.ndarray) -> np.ndarray:
    out = []
    for end in range(len(values)):
        v = values[max(0, end - window + 1):end + 1]
        patterns = np.zeros(6, dtype=np.int64)
        lookup = {(0, 1, 2): 0, (0, 2, 1): 1, (1, 0, 2): 2,
                  (1, 2, 0): 3, (2, 0, 1): 4, (2, 1, 0): 5}
        for start in range(len(v) - 2):
            patterns[lookup[tuple(np.argsort(v[start:start + 3], kind="stable"))]] += 1
        p = patterns / max(1, len(v) - 2)
        entropy = -np.sum(np.where(p > 0, p * np.log(np.maximum(p, 1e-12)), 0)) / np.log(6)
        signs = np.sign(v)
        valid = (signs[:-1] != 0) & (signs[1:] != 0)
        flips = (signs[:-1] * signs[1:] < 0) & valid
        flip_rate = flips.sum() / max(1, valid.sum())
        run = current = 0
        previous = 0
        for sign in signs:
            current = current + 1 if sign != 0 and sign == previous else int(sign != 0)
            previous = sign
            run = max(run, current)
        bins = np.searchsorted(cuts, v, side="right")
        counts = np.bincount(bins, minlength=5) / len(v)
        bin_entropy = -np.sum(np.where(counts > 0, counts * np.log(np.maximum(counts, 1e-12)), 0)) / np.log(5)
        out.append((entropy, flip_rate, run / len(v), bin_entropy))
    return np.asarray(out, np.float32)


def test_t06_matches_naive_reference() -> None:
    p = parameters()
    values = np.array([0, 1, 1, -1, 0, -1, -1, 2, 2, 2, -2, 0, 3], np.float32)
    channels = np.zeros((len(values), 8), np.float32)
    channels[:, 0] = values
    actual = t06(channels, p)
    for window, offset in ((64, 0), (256, 32)):
        expected = naive_t06_channel(values, window, p.bins[:, 0])
        np.testing.assert_allclose(actual[:, offset:offset + 4], expected, atol=1e-6)


def test_signature_area_and_prefix() -> None:
    increments = np.array([[1., 0.], [0., 1.], [-1., 0.]], np.float32)
    signed = _signature(increments[:2], 64)[-1, 2:].reshape(2, 2)
    np.testing.assert_allclose(signed[0, 1] - signed[1, 0], 1.0, atol=1e-6)
    full = _signature(increments, 2)
    prefix = _signature(increments[:2], 2)
    np.testing.assert_allclose(full[:2], prefix, atol=1e-6)


if __name__ == "__main__":
    test_t06_matches_naive_reference()
    test_signature_area_and_prefix()
    print("wave4 feature tests: ok")
