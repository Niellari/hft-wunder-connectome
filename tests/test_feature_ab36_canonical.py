"""Deterministic acceptance checks for canonical-v1 engines (no model training)."""

from __future__ import annotations

import math

import numpy as np

from hft.features.feature_ab36_canonical import (
    BOCPDBatchState,
    BOCPDParams,
    ExtremumParams,
    MSentParams,
    RollingSampEn,
    transform_bocpd,
    transform_bocpd_batch,
    transform_msent,
    transform_msent_batch,
    transform_pivot,
)


def test_prefix_and_pivot_confirmation() -> None:
    x = np.zeros((64, 4))
    x[:, 0] = np.r_[np.arange(10), np.full(5, 9), np.arange(8, -1, -1), np.zeros(40)]
    p = ExtremumParams(np.ones(4))
    a, _ = transform_pivot(x, p)
    y = x.copy()
    y[32:] += 99
    b, _ = transform_pivot(y, p)
    np.testing.assert_array_equal(a[:32], b[:32])
    assert np.isfinite(a).all()


def test_bocpd_normalization_and_prefix() -> None:
    rng = np.random.default_rng(3)
    x = rng.normal(size=(128, 4))
    p = BOCPDParams(np.zeros(4), np.ones(4))
    a = transform_bocpd(x, p)
    y = x.copy()
    y[80:] += 10
    b = transform_bocpd(y, p)
    np.testing.assert_allclose(a[:80], b[:80], rtol=0, atol=0)
    assert np.isfinite(a).all()
    assert np.all((a[:, 0::3] >= 0) & (a[:, 0::3] <= 1))
    assert np.all((a[:, 1::3] >= 0) & (a[:, 1::3] <= 128))


def _bocpd_scalar_oracle(z: np.ndarray) -> np.ndarray:
    """Independent scalar enumeration of the capped NIG BOCPD posterior."""
    out = np.zeros((len(z), 3))
    lp = [0.0] + [-math.inf] * 128
    states = [(z[0] / 2, 2.0, 2.5, 1 + 0.25 * z[0] * z[0])] + [(0.0, 1.0, 2.0, 1.0)] * 128
    out[0] = [1.0, 0.0, 0.0]
    for t, zz in enumerate(z[1:], 1):
        lw = [-math.inf] * 129
        cp = []
        for r, (mu, k, a, b) in enumerate(states):
            h = 1.0 if r == 128 else 1 / 128
            cp.append(lp[r] + math.log(h))
            if r < 128:
                df = 2 * a
                scale = math.sqrt(b * (k + 1) / (a * k))
                q = (zz - mu) / scale
                ell = (
                    math.lgamma((df + 1) / 2)
                    - math.lgamma(df / 2)
                    - 0.5 * math.log(df * math.pi)
                    - math.log(scale)
                    - ((df + 1) / 2) * math.log1p(q * q / df)
                )
                lw[r + 1] = lp[r] + math.log(127 / 128) + ell
        df = 4.0
        q = zz
        fresh = (
            math.lgamma(2.5)
            - math.lgamma(2.0)
            - 0.5 * math.log(df * math.pi)
            - 2.5 * math.log1p(q * q / df)
        )
        m = max(cp)
        lw[0] = fresh + m + math.log(sum(math.exp(v - m) for v in cp))
        m = max(lw)
        lp = [v - m - math.log(sum(math.exp(w - m) for w in lw)) for v in lw]
        next_states = [(zz / 2, 2.0, 2.5, 1 + 0.25 * zz * zz)]
        for mu, k, a, b in states[:128]:
            kk = k + 1
            next_states.append(
                ((k * mu + zz) / kk, kk, a + 0.5, b + 0.5 * (k / kk) * (zz - mu) ** 2)
            )
        states = next_states
        p = np.exp(lp)
        out[t] = [
            sum(p[:5]),
            sum(r * v for r, v in enumerate(p)),
            -sum(v * w for v, w in zip(p, lp) if v > 0),
        ]
    return out


def test_bocpd_vector_posterior_matches_scalar_oracle() -> None:
    z = np.array([0.0, 0.2, -0.1, 1.1, 1.0, -0.3, 0.05, 0.4, -0.8, 0.1])
    x = np.tile(np.cumsum(z)[:, None], (1, 4))
    got = transform_bocpd(x, BOCPDParams(np.zeros(4), np.ones(4))).reshape(len(z), 4, 3)[:, 0]
    np.testing.assert_allclose(got, _bocpd_scalar_oracle(z), rtol=2e-6, atol=2e-6)


def test_bocpd_compiled_batch_matches_streaming_reference() -> None:
    rng = np.random.default_rng(32)
    levels = rng.normal(size=(3, 97, 4)).cumsum(axis=1)
    params = BOCPDParams(np.array([0.1, -0.2, 0.3, -0.1]), np.array([0.5, 0.7, 1.1, 0.9]))
    steps = np.array([0, 1, 7, 16, 35, 96])
    got = transform_bocpd_batch(levels, params, steps)
    expected = []
    for sequence in levels:
        state = BOCPDBatchState(4)
        values = []
        for t, row in enumerate(sequence):
            difference = np.zeros(4) if t == 0 else row - sequence[t - 1]
            z = np.clip((difference - params.median) / params.scale, -20.0, 20.0)
            value = state.step(z)
            if t in set(steps.tolist()):
                values.append(value)
        expected.append(np.asarray(values).reshape(len(steps), -1))
    np.testing.assert_allclose(got, np.asarray(expected), rtol=2e-6, atol=2e-6)


def test_msent_incremental_matches_bruteforce_state() -> None:
    rng = np.random.default_rng(4)
    z = rng.normal(size=800)
    s = RollingSampEn(z[:512], 0.2)
    for end in range(527, 800, 16):
        s.advance(z[end - 15 : end + 1])
        ref = RollingSampEn(z[end - 511 : end + 1], 0.2)
        assert (s.a, s.b) == (ref.a, ref.b)
    out = transform_msent(np.tile(z[:, None], (1, 4)), MSentParams(np.ones(4)))
    assert np.isfinite(out).all()
    assert not out[:511].any()


def _sampen_direct(window: np.ndarray, tau: int, rho: float) -> tuple[float, float]:
    coarse = window.reshape(-1, tau).mean(axis=1)
    count = len(coarse) - 2
    a = b = 0
    for left in range(count - 1):
        for right in range(left + 1, count):
            if np.max(np.abs(coarse[left : left + 2] - coarse[right : right + 2])) <= rho:
                b += 1
            if np.max(np.abs(coarse[left : left + 3] - coarse[right : right + 3])) <= rho:
                a += 1
    return (-np.log(a / b), 1.0) if a and b else (0.0, 0.0)


def test_msent_compiled_refreshes_equal_direct_for_random_constant_and_repeating() -> None:
    rng = np.random.default_rng(91)
    sources = (
        rng.normal(size=640),
        np.ones(640),
        np.resize(np.array([0.0, 1.0, 0.0, -1.0, 0.5]), 640),
    )
    params = MSentParams(np.ones(4))
    steps = np.array([510, 511, 527, 528, 543, 639])
    for source in sources:
        levels = np.tile(source[:, None], (1, 4))[None, :, :]
        got = transform_msent_batch(levels, params, steps)[0].reshape(len(steps), 4, 3, 2)
        for step_index, step in enumerate(steps):
            for scale_index, tau in enumerate((1, 4, 8)):
                if step < 511:
                    expected = (0.0, 0.0)
                else:
                    refresh = 511 + 16 * ((int(step) - 511) // 16)
                    expected = _sampen_direct(source[refresh - 511 : refresh + 1], tau, 0.2)
                np.testing.assert_allclose(
                    got[step_index, 0, scale_index], expected, rtol=0, atol=1e-6
                )


def test_all_canonical_families_are_causal_and_schema_aligned() -> None:
    from hft.features.feature_ab36 import family_schema, fit, transform

    rng = np.random.default_rng(12)
    train = [rng.normal(size=(768, 112)).astype(np.float32) for _ in range(2)]
    raw = rng.normal(size=(768, 112)).astype(np.float32)
    for family in ("PIVOT", "LEVEL", "LINES", "BREAK", "SHAPE", "BOCPD", "MSENT"):
        params = fit(family, train)
        first = transform(family, raw, params)
        altered = raw.copy()
        altered[600:] += 1000
        second = transform(family, altered, params)
        assert first.shape == (768, len(family_schema(family, params)))
        assert np.isfinite(first).all()
        np.testing.assert_allclose(first[:600], second[:600], rtol=0, atol=0)
