"""Минимальные проверки причинности генераторов реестра A/B."""

from __future__ import annotations

import numpy as np

from hft.features.feature_ab36 import family_schema, fit, transform


def test_cross_future_does_not_change_past() -> None:
    rng = np.random.default_rng(42)
    train = [rng.normal(size=(1024, 112)).astype(np.float32) for _ in range(3)]
    raw = rng.normal(size=(1024, 112)).astype(np.float32)
    params = fit("CROSS", train)
    original = transform("CROSS", raw, params)
    altered = raw.copy()
    altered[700:] += 10_000.0
    changed = transform("CROSS", altered, params)
    np.testing.assert_allclose(original[:700], changed[:700], rtol=0, atol=0)
    assert original.shape[1] == len(family_schema("CROSS", params))


def test_cross_finite_on_constant_sequence() -> None:
    raw = np.zeros((1024, 112), dtype=np.float32)
    params = fit("CROSS", [raw])
    result = transform("CROSS", raw, params)
    assert np.isfinite(result).all()


def test_reused_historical_generators_are_finite_and_schema_aligned() -> None:
    rng = np.random.default_rng(7)
    # structural.fit разделяет train на восемь диагностических блоков.
    rows = [rng.normal(size=(512, 112)).astype(np.float32) for _ in range(8)]
    for family in ("R01", "R02", "R03", "E04_CONTROL", "R04", "R05", "R09", "R10"):
        params = fit(family, rows)
        result = transform(family, rows[0], params)
        assert result.shape == (512, len(family_schema(family, params)))
        assert np.isfinite(result).all(), family
