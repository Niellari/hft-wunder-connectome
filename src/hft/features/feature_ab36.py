"""Причинные добавки для реестра A/B 36 поверх замороженного F2-192.

Модуль намеренно не строит полный F2: runner получает 192 колонки A из
подготовленного parquet, а здесь рассчитывает только добавленное семейство.
Все подгоняемые параметры вычисляются исключительно из train-последовательностей.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np

from hft.features.feature_ab36_canonical import (
    break_schema as _break_schema_v1,
)
from hft.features.feature_ab36_canonical import (
    fit_bocpd as _fit_bocpd_v1,
)
from hft.features.feature_ab36_canonical import (
    fit_extrema as _fit_extrema_v1,
)
from hft.features.feature_ab36_canonical import (
    fit_msent as _fit_msent_v1,
)
from hft.features.feature_ab36_canonical import (
    level_schema as _level_schema_v1,
)
from hft.features.feature_ab36_canonical import (
    lines_schema as _lines_schema_v1,
)
from hft.features.feature_ab36_canonical import (
    msent_schema as _msent_schema_v1,
)
from hft.features.feature_ab36_canonical import (
    pivot_schema as _pivot_schema_v1,
)
from hft.features.feature_ab36_canonical import (
    price_aggregates as _price_aggregates_v1,
)
from hft.features.feature_ab36_canonical import (
    shape_schema as _shape_schema_v1,
)
from hft.features.feature_ab36_canonical import (
    transform_bocpd as _bocpd_v1,
)
from hft.features.feature_ab36_canonical import (
    transform_level_break as _level_break_v1,
)
from hft.features.feature_ab36_canonical import (
    transform_lines_shape as _lines_shape_v1,
)
from hft.features.feature_ab36_canonical import (
    transform_msent as _msent_v1,
)
from hft.features.feature_ab36_canonical import (
    transform_pivot as _pivot_v1,
)
from hft.features.micro import history, snapshot, structural
from hft.training.catboost_micro import (
    FEATURE_COLUMNS,
    GROUPS,
    PRICE_GROUPS,
    VOLUME_GROUPS,
    FeatureParameters,
    feature_schema,
)
from hft.training.catboost_micro import (
    transform as f_transform,
)

EPS = np.float32(1e-6)


def _previous_ema(values: np.ndarray, span: int) -> np.ndarray:
    """Причинная EMA: строка t видит только историю строго до t."""
    alpha = np.float32(2.0 / (span + 1.0))
    result = np.empty_like(values, dtype=np.float32)
    state = np.zeros(values.shape[1], dtype=np.float32)
    for index, value in enumerate(values):
        result[index] = state
        state = (1.0 - alpha) * state + alpha * value
    return result


def _price_aggregates(raw: np.ndarray) -> np.ndarray:
    """Четыре P_g: медианы четырёх price-like групп, без будущих строк."""
    return np.column_stack([np.median(raw[:, group], axis=1) for group in PRICE_GROUPS]).astype(
        np.float32
    )


@dataclass(frozen=True)
class CrossParams:
    scale: np.ndarray

    def serializable(self) -> dict[str, Any]:
        return {
            "scale": self.scale.tolist(),
            "ema_pairs": [[8, 32], [32, 128], [128, 512]],
            "age_cap": 512,
        }


@dataclass(frozen=True)
class GroupPCAParams:
    """Точная PCA-форма исторического GROUP_PCA_PRICE, обученная только на train."""

    mean: tuple[np.ndarray, ...]
    scale: tuple[np.ndarray, ...]
    components: tuple[np.ndarray, ...]

    def serializable(self) -> dict[str, Any]:
        return {
            "mean": [value.tolist() for value in self.mean],
            "scale": [value.tolist() for value in self.scale],
            "components": [value.tolist() for value in self.components],
        }


@dataclass(frozen=True)
class Micro4EventsParams:
    scale: np.ndarray

    def serializable(self) -> dict[str, Any]:
        return {
            "scale": self.scale.tolist(),
            "quantile": 0.90,
            "source": "hft.features.feature_ab36._micro4_events",
        }


@dataclass(frozen=True)
class StackParams:
    scale: np.ndarray

    def serializable(self) -> dict[str, Any]:
        return {
            "scale": self.scale.tolist(),
            "ema_spans": [8, 32, 128, 512],
            "efficiency_window": 64,
        }


@dataclass(frozen=True)
class EventAgeParams:
    threshold: np.ndarray

    def serializable(self) -> dict[str, Any]:
        return {
            "threshold": self.threshold.tolist(),
            "quantile": 0.90,
            "fit": "train-only non-zero absolute aggregate deltas",
        }


@dataclass(frozen=True)
class HawksParams:
    threshold: np.ndarray

    def serializable(self) -> dict[str, Any]:
        return {
            "threshold": self.threshold.tolist(),
            "quantile": 0.90,
            "series": "i0/i1 price aggregate",
        }


@dataclass(frozen=True)
class OrdentParams:
    threshold: np.ndarray

    def serializable(self) -> dict[str, Any]:
        return {
            "threshold": self.threshold.tolist(),
            "quantile": 0.75,
            "event_window": 256,
            "pattern_length": 3,
        }


def _delta(raw: np.ndarray) -> np.ndarray:
    result = np.zeros_like(raw, dtype=np.float32)
    result[1:] = raw[1:] - raw[:-1]
    return result


def _micro4_events(raw: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Причинные MICRO4-события с train-only порогами для каждого входа."""
    absolute_delta = np.abs(_delta(raw))
    changed = absolute_delta > np.asarray(scale, dtype=np.float32)
    groups: list[np.ndarray] = []
    micro4_groups = tuple(np.arange(start, start + 22) for start in (0, 22, 52, 74))
    for group in micro4_groups:
        event = changed[:, group].mean(axis=1)
        magnitude = absolute_delta[:, group].mean(axis=1)
        signed = _delta(raw[:, group]).mean(axis=1)
        age = np.zeros(len(raw), dtype=np.float32)
        run = np.zeros(len(raw), dtype=np.float32)
        count = np.zeros(len(raw), dtype=np.float32)
        decayed_count = 0.0
        for row_ix, hit in enumerate(event > 0.25):
            age[row_ix] = 0 if hit else (age[row_ix - 1] + 1 if row_ix else 0)
            run[row_ix] = run[row_ix - 1] + 1 if hit and row_ix else float(hit)
            decayed_count = 0.95 * decayed_count + float(hit)
            count[row_ix] = decayed_count
        groups.append(
            np.column_stack(
                (
                    age,
                    run,
                    count,
                    magnitude,
                    signed,
                    _ema_current(_delta(signed[:, None]), 32)[:, 0],
                )
            )
        )
    return np.column_stack(groups).astype(np.float32)


def _fit_group_pca(
    rows: list[np.ndarray], groups: tuple[np.ndarray, ...], components_count: int
) -> GroupPCAParams:
    """Повторяет историческую group-PCA: train z-score и фиксированные старшие компоненты."""
    selected = np.concatenate(rows, axis=0).astype(np.float32, copy=False)
    means: list[np.ndarray] = []
    scales: list[np.ndarray] = []
    components: list[np.ndarray] = []
    for group in groups:
        values = selected[:, group].astype(np.float64, copy=False)
        mean = values.mean(axis=0)
        scale = np.sqrt(np.maximum(values.var(axis=0), 1e-6))
        covariance = (
            ((values - mean) / scale).T @ ((values - mean) / scale) / max(len(values) - 1, 1)
        )
        _, vectors = np.linalg.eigh(covariance)
        means.append(mean.astype(np.float32))
        scales.append(scale.astype(np.float32))
        components.append(vectors[:, -components_count:].T[::-1].astype(np.float32))
    return GroupPCAParams(tuple(means), tuple(scales), tuple(components))


def fit_cross(rows: list[np.ndarray]) -> CrossParams:
    values = np.concatenate([_price_aggregates(row) for row in rows], axis=0)
    q25, q75 = np.quantile(values, [0.25, 0.75], axis=0)
    return CrossParams(np.maximum(q75 - q25, EPS).astype(np.float32))


def cross_schema() -> list[str]:
    names: list[str] = []
    for group in range(4):
        for fast, slow in ((8, 32), (32, 128), (128, 512)):
            prefix = f"cross_p{group}_{fast}_{slow}"
            names.extend(
                (
                    f"{prefix}_gap",
                    f"{prefix}_sign",
                    f"{prefix}_changed",
                    f"{prefix}_age",
                    f"{prefix}_valid",
                )
            )
    return names


def transform_cross(raw: np.ndarray, params: CrossParams) -> np.ndarray:
    """CROSS: gap, sign, факт/возраст пересечения и явный valid.

    До получения обоих EMA-горизонтов first-cross не существует; возраст равен
    cap, valid=0. Будущие строки никогда не меняют уже рассчитанные значения.
    """
    price = _price_aggregates(raw)
    columns: list[np.ndarray] = []
    for fast, slow in ((8, 32), (32, 128), (128, 512)):
        # Current levels update EMA текущим значением, но пересечение определяют
        # только уже доступные на t уровни. Это причинное чтение P[:t+1].
        ema_fast = _previous_ema(price, fast)
        ema_slow = _previous_ema(price, slow)
        # States above describe history <t; incorporate P_t once for current EMA.
        alpha_fast = np.float32(2.0 / (fast + 1.0))
        alpha_slow = np.float32(2.0 / (slow + 1.0))
        ema_fast = (1.0 - alpha_fast) * ema_fast + alpha_fast * price
        ema_slow = (1.0 - alpha_slow) * ema_slow + alpha_slow * price
        gap = (ema_fast - ema_slow) / (params.scale + EPS)
        sign = np.sign(gap).astype(np.float32)
        changed = np.zeros_like(gap, dtype=np.float32)
        age = np.full_like(gap, 512.0, dtype=np.float32)
        valid = np.zeros_like(gap, dtype=np.float32)
        last = np.full(4, -1, dtype=np.int32)
        previous = np.zeros(4, dtype=np.float32)
        for index in range(len(price)):
            ready = index >= slow
            if ready:
                valid[index] = 1.0
                changed[index] = (
                    (sign[index] != 0) & (previous != 0) & (sign[index] != previous)
                ).astype(np.float32)
                last[changed[index].astype(bool)] = index
                known = last >= 0
                age[index, known] = np.minimum(512, index - last[known])
                previous = sign[index]
        columns.extend((gap, sign, changed, age, valid))
    return np.column_stack(columns).astype(np.float32, copy=False)


def _ema_current(value: np.ndarray, span: int) -> np.ndarray:
    alpha = np.float32(2.0 / (span + 1.0))
    state = np.zeros(value.shape[1], np.float32)
    result = np.empty_like(value, np.float32)
    for index, row in enumerate(value):
        state = (1.0 - alpha) * state + alpha * row
        result[index] = state
    return result


def _stack_schema() -> list[str]:
    names: list[str] = []
    for group in range(4):
        names.extend(
            (
                f"stack_g{group}_ema_order",
                f"stack_g{group}_slope_alignment",
                f"stack_g{group}_er64",
                f"stack_g{group}_kama_residual",
            )
        )
    return names


def fit_stack(rows: list[np.ndarray]) -> StackParams:
    values = np.concatenate([_price_aggregates(row) for row in rows], axis=0)
    q25, q75 = np.quantile(values, [0.25, 0.75], axis=0)
    return StackParams(np.maximum(q75 - q25, EPS).astype(np.float32))


def transform_stack(raw: np.ndarray, params: StackParams) -> np.ndarray:
    """STACK: EMA-порядок, согласованность наклонов, ER64 и causal KAMA-residual."""
    price = _price_aggregates(raw)
    levels = [_ema_current(price, span) for span in (8, 32, 128, 512)]
    order = (
        (levels[0] > levels[1]).astype(np.float32)
        + (levels[1] > levels[2]).astype(np.float32)
        + (levels[2] > levels[3]).astype(np.float32)
    ) / 3.0
    slope_count = np.zeros_like(price, np.float32)
    for level in levels:
        slope = np.zeros_like(level)
        slope[8:] = level[8:] - level[:-8]
        slope_count += (slope > 0).astype(np.float32)
    slope_count /= 4.0
    er = np.zeros_like(price, np.float32)
    changes = np.abs(np.diff(price, axis=0, prepend=price[:1]))
    for index in range(64, len(price)):
        er[index] = np.abs(price[index] - price[index - 64]) / (
            changes[index - 63 : index + 1].sum(axis=0) + EPS
        )
    kama = np.empty_like(price, np.float32)
    state = np.zeros(price.shape[1], np.float32)
    for index, row in enumerate(price):
        smooth = (
            er[index] * (np.float32(2.0 / 3.0) - np.float32(2.0 / 31.0)) + np.float32(2.0 / 31.0)
        ) ** 2
        state = state + smooth * (row - state)
        kama[index] = state
    return (
        np.column_stack((order, slope_count, er, (price - kama) / (params.scale + EPS)))
        .reshape(len(raw), 4, 4)
        .transpose(0, 2, 1)
        .reshape(len(raw), 16)
        .astype(np.float32, copy=False)
    )


def _band_schema() -> list[str]:
    return [
        f"band_g{group}_{name}"
        for group in range(4)
        for name in ("energy_fast", "energy_mid", "energy_fast_share")
    ]


def transform_band(raw: np.ndarray) -> np.ndarray:
    """BAND: causal filter-bank energy для четырёх price-групп."""
    price = _price_aggregates(raw)
    delta = np.diff(price, axis=0, prepend=price[:1])
    e8, e32, e128 = (_ema_current(delta, span) for span in (8, 32, 128))
    fast, middle = e8 - e32, e32 - e128
    energy_fast, energy_mid = _ema_current(fast * fast, 128), _ema_current(middle * middle, 128)
    return (
        np.column_stack((energy_fast, energy_mid, energy_fast / (energy_fast + energy_mid + EPS)))
        .reshape(len(raw), 3, 4)
        .transpose(0, 2, 1)
        .reshape(len(raw), 12)
        .astype(np.float32, copy=False)
    )


def _resid_schema() -> list[str]:
    return [f"resid_g{group}_z{span}" for group in range(4) for span in (32, 256)]


def transform_resid(raw: np.ndarray) -> np.ndarray:
    """RESID: только нормированный high-pass residual; signed r не дублируется."""
    price = _price_aggregates(raw)
    values: list[np.ndarray] = []
    for span in (32, 256):
        residual = price - _ema_current(price, span)
        energy = _ema_current(residual * residual, span)
        values.append(residual / (np.sqrt(energy) + EPS))
    return (
        np.column_stack(values)
        .reshape(len(raw), 2, 4)
        .transpose(0, 2, 1)
        .reshape(len(raw), 8)
        .astype(np.float32, copy=False)
    )


def _wave_schema() -> list[str]:
    return [
        f"wave_g{group}_{name}"
        for group in range(4)
        for name in ("e8_share", "e32_share", "e128_share", "e256_share", "energy_total")
    ]


def transform_wave(raw: np.ndarray) -> np.ndarray:
    """WAVE: причинная нормированная энергия разности соседних блоков delta."""
    price = _price_aggregates(raw)
    delta = np.diff(price, axis=0, prepend=price[:1])
    n = len(raw)
    cumulative = np.vstack(
        (np.zeros((1, 4), np.float64), np.cumsum(delta, axis=0, dtype=np.float64))
    )
    energies: list[np.ndarray] = []
    for horizon in (8, 32, 128, 256):
        contrast = np.zeros((n, 4), np.float32)
        for index in range(2 * horizon - 1, n):
            recent = (cumulative[index + 1] - cumulative[index + 1 - horizon]) / horizon
            prior = (
                cumulative[index + 1 - horizon] - cumulative[index + 1 - 2 * horizon]
            ) / horizon
            contrast[index] = recent - prior
        energies.append(_ema_current(contrast * contrast, 256))
    total = np.add.reduce(energies)
    shares = [energy / (total + EPS) for energy in energies]
    return (
        np.column_stack((*shares, total))
        .reshape(n, 5, 4)
        .transpose(0, 2, 1)
        .reshape(n, 20)
        .astype(np.float32, copy=False)
    )


def _evage_schema() -> list[str]:
    labels = ("age", "count16", "count64", "count256", "quiet64", "interval_cv8", "interval_valid")
    return [f"evage_g{group}_{label}" for group in range(4) for label in labels]


def fit_evage(rows: list[np.ndarray]) -> EventAgeParams:
    changes = np.concatenate(
        [
            np.abs(np.diff(_price_aggregates(raw), axis=0, prepend=_price_aggregates(raw)[:1]))
            for raw in rows
        ],
        axis=0,
    )
    threshold = np.empty(4, np.float32)
    for group in range(4):
        nonzero = changes[:, group][changes[:, group] > 0]
        threshold[group] = np.quantile(nonzero, 0.90) if len(nonzero) else 1.0
    return EventAgeParams(np.maximum(threshold, EPS))


def transform_evage(raw: np.ndarray, params: EventAgeParams) -> np.ndarray:
    """EVAGE с train-only порогом и reset состояния на входе в каждую sequence."""
    value = _price_aggregates(raw)
    change = np.diff(value, axis=0, prepend=value[:1])
    event = np.abs(change) > params.threshold
    n = len(raw)
    output = np.zeros((n, 4, 7), np.float32)
    for group in range(4):
        hits: list[int] = []
        last = -1
        cumulative = np.concatenate(([0], np.cumsum(event[:, group], dtype=np.int32)))
        for index in range(n):
            if event[index, group]:
                hits.append(index)
                last = index
            recent16 = cumulative[index + 1] - cumulative[max(0, index + 1 - 16)]
            recent64 = cumulative[index + 1] - cumulative[max(0, index + 1 - 64)]
            recent256 = cumulative[index + 1] - cumulative[max(0, index + 1 - 256)]
            age = min(512, index - last) if last >= 0 else 512
            intervals = (
                np.diff(np.asarray(hits[-9:], dtype=np.float32))
                if len(hits) >= 2
                else np.empty(0, np.float32)
            )
            valid = float(len(intervals) >= 8)
            cv = float(intervals.std() / (intervals.mean() + EPS)) if valid else 0.0
            output[index, group] = (
                age,
                recent16,
                recent64,
                recent256,
                1.0 - recent64 / 64.0,
                cv,
                valid,
            )
    return output.reshape(n, 28)


def _evflow_schema() -> list[str]:
    labels = (
        "direction64",
        "direction256",
        "magnitude_ratio64",
        "magnitude_ratio256",
        "row_pressure64",
    )
    return [f"evflow_g{group}_{label}" for group in range(4) for label in labels]


def transform_evflow(raw: np.ndarray, params: EventAgeParams) -> np.ndarray:
    """EVFLOW: event-time sign pressure; state includes current confirmed event only."""
    price = _price_aggregates(raw)
    delta = np.diff(price, axis=0, prepend=price[:1])
    event = np.abs(delta) > params.threshold
    n = len(raw)
    output = np.zeros((n, 4, 5), np.float32)
    alpha = np.float32(2.0 / 65.0)
    for group in range(4):
        queues = {64: deque(), 256: deque()}
        counts = {64: np.zeros(2, np.float32), 256: np.zeros(2, np.float32)}
        magnitudes = {64: np.zeros(2, np.float32), 256: np.zeros(2, np.float32)}
        pressure = 0.0
        for index in range(n):
            sign = 0
            magnitude = 0.0
            if event[index, group]:
                sign = 1 if delta[index, group] > 0 else -1
                magnitude = float(abs(delta[index, group]))
                bucket = 0 if sign > 0 else 1
                for width in (64, 256):
                    queue = queues[width]
                    if len(queue) == width:
                        old_bucket, old_magnitude = queue.popleft()
                        counts[width][old_bucket] -= 1
                        magnitudes[width][old_bucket] -= old_magnitude
                    queue.append((bucket, magnitude))
                    counts[width][bucket] += 1
                    magnitudes[width][bucket] += magnitude
            impulse = 1.0 if sign > 0 else (-1.0 if sign < 0 else 0.0)
            pressure = (1.0 - alpha) * pressure + alpha * impulse

            def stats(width: int) -> tuple[float, float]:
                positive, negative = counts[width]
                direction = (positive - negative) / (positive + negative + EPS)
                ratio = magnitudes[width][0] / (magnitudes[width][1] + EPS)
                return float(direction), float(ratio)

            d64, r64 = stats(64)
            d256, r256 = stats(256)
            output[index, group] = (d64, d256, r64, r256, pressure)
    return output.reshape(n, 20)


def _lead_schema() -> list[str]:
    return [
        f"lead_pair{pair}_{name}"
        for pair in range(2)
        for name in ("best_signed_rho", "best_lag", "directional_abs_gap", "valid")
    ]


def _rolling_corr_lag(
    source: np.ndarray, target: np.ndarray, lag: int, window: int = 256
) -> np.ndarray:
    """Corr(source[t-lag], target[t]) over trailing matched pairs, valid after W samples."""
    n = len(source)
    result = np.zeros(n, np.float32)
    x, y = source[:-lag], target[lag:]
    sums = [
        np.concatenate(([0.0], np.cumsum(values, dtype=np.float64)))
        for values in (x, y, x * x, y * y, x * y)
    ]
    index = np.arange(len(x))
    left = np.maximum(0, index + 1 - window)
    count = index + 1 - left
    sx, sy, sxx, syy, sxy = (array[index + 1] - array[left] for array in sums)
    covariance = sxy - sx * sy / count
    vx = sxx - sx * sx / count
    vy = syy - sy * sy / count
    corr = covariance / np.sqrt(np.maximum(vx * vy, EPS))
    corr[(count < window) | (vx <= EPS) | (vy <= EPS)] = 0.0
    result[lag:] = corr.astype(np.float32)
    return result


def transform_lead(raw: np.ndarray) -> np.ndarray:
    """LEAD: две соответствующие bid/ask пары i1→i0 и i0→i1, W=256."""
    price = _price_aggregates(raw)
    delta = np.diff(price, axis=0, prepend=price[:1])
    n = len(raw)
    output = np.zeros((n, 2, 4), np.float32)
    lags = np.asarray((1, 2, 4, 8, 16), np.int32)
    for pair, (left, right) in enumerate(((0, 2), (1, 3))):
        forward = np.column_stack(
            [_rolling_corr_lag(delta[:, right], delta[:, left], int(lag)) for lag in lags]
        )
        backward = np.column_stack(
            [_rolling_corr_lag(delta[:, left], delta[:, right], int(lag)) for lag in lags]
        )
        f_idx = np.argmax(np.abs(forward), axis=1)
        b_idx = np.argmax(np.abs(backward), axis=1)
        f_best = forward[np.arange(n), f_idx]
        b_best = backward[np.arange(n), b_idx]
        output[:, pair] = np.column_stack(
            (
                f_best,
                lags[f_idx],
                np.abs(f_best) - np.abs(b_best),
                (np.arange(n) >= 271).astype(np.float32),
            )
        )
    return output.reshape(n, 8)


def _recur_schema() -> list[str]:
    return [f"recur_g{group}_{name}" for group in range(4) for name in ("rr_1d", "rr_2d", "valid")]


def transform_recur(raw: np.ndarray) -> np.ndarray:
    """RECUR: непрерывная recurrence rate, без дискретизации T09."""
    price = _price_aggregates(raw)
    delta = np.diff(price, axis=0, prepend=price[:1])
    energy_prev = _previous_ema(delta * delta, 256)
    z = delta / (np.sqrt(energy_prev) + EPS)
    lags = (1, 2, 4, 8, 16, 32, 64, 128)
    n = len(raw)
    one = np.zeros((n, 4), np.float32)
    two = np.zeros((n, 4), np.float32)
    for index in range(132, n):
        first = np.asarray([np.abs(z[index] - z[index - lag]) <= 0.5 for lag in lags], np.float32)
        second = np.asarray(
            [
                np.sqrt((z[index] - z[index - lag]) ** 2 + (z[index - 4] - z[index - lag - 4]) ** 2)
                <= 0.75
                for lag in lags
            ],
            np.float32,
        )
        one[index] = first.mean(axis=0)
        two[index] = second.mean(axis=0)
    valid = (np.arange(n) >= 132).astype(np.float32)[:, None] * np.ones((1, 4), np.float32)
    return np.column_stack((one, two, valid)).reshape(n, 3, 4).transpose(0, 2, 1).reshape(n, 12)


def _acf_schema() -> list[str]:
    return [
        f"acf_g{group}_{name}"
        for group in range(4)
        for name in ("rho1", "rho4", "decay_lag", "innovation", "valid")
    ]


def _rolling_phi_and_variance(
    delta: np.ndarray, window: int = 256
) -> tuple[np.ndarray, np.ndarray]:
    """AR(1) phi и variance строго из пар, завершившихся до текущей строки."""
    n = len(delta)
    phi = np.zeros((n, 4), np.float32)
    variance = np.zeros((n, 4), np.float32)
    x, y = delta[:-1], delta[1:]
    sums = [
        np.vstack((np.zeros((1, 4)), np.cumsum(v, axis=0, dtype=np.float64)))
        for v in (x * x, x * y, y * y)
    ]
    for t in range(window + 1, n):
        # Pairs ending <= t-1: y indices [t-window-1, t-1), exactly 256 past pairs.
        left, right = t - window - 1, t - 1
        sxx = sums[0][right] - sums[0][left]
        sxy = sums[1][right] - sums[1][left]
        syy = sums[2][right] - sums[2][left]
        p = sxy / np.maximum(sxx, EPS)
        phi[t] = p
        variance[t] = np.maximum((syy - 2 * p * sxy + p * p * sxx) / window, EPS)
    return phi, variance


def transform_acf(raw: np.ndarray) -> np.ndarray:
    """ACF: row-window correlations и causal AR(1) innovation."""
    price = _price_aggregates(raw)
    delta = np.diff(price, axis=0, prepend=price[:1])
    n = len(raw)
    correlations = {
        lag: np.column_stack(
            [_rolling_corr_lag(delta[:, group], delta[:, group], lag) for group in range(4)]
        )
        for lag in (1, 2, 4, 8, 16, 32)
    }
    decay = np.full((n, 4), 32.0, np.float32)
    for lag in (1, 2, 4, 8, 16, 32):
        unset = decay == 32
        decay[unset & (np.abs(correlations[lag]) < np.exp(-1))] = lag
    phi, variance = _rolling_phi_and_variance(delta)
    innovation = np.zeros_like(delta)
    innovation[1:] = (delta[1:] - phi[1:] * delta[:-1]) / (np.sqrt(variance[1:]) + EPS)
    valid = (np.arange(n) >= 257).astype(np.float32)[:, None] * np.ones((1, 4), np.float32)
    return (
        np.column_stack((correlations[1], correlations[4], decay, innovation, valid))
        .reshape(n, 5, 4)
        .transpose(0, 2, 1)
        .reshape(n, 20)
    )


def _surpr_schema() -> list[str]:
    return [
        f"surpr_g{group}_{name}" for group in range(4) for name in ("z", "cusum_up", "cusum_down")
    ]


def transform_surpr(raw: np.ndarray) -> np.ndarray:
    """SURPR: previous-state normalized surprise и persistent capped CUSUM."""
    price = _price_aggregates(raw)
    delta = np.diff(price, axis=0, prepend=price[:1])
    n = len(raw)
    mean = _previous_ema(delta, 256)
    deviation = delta - mean
    variance = _previous_ema(deviation * deviation, 256)
    z = (delta - mean) / (np.sqrt(variance) + EPS)
    up = np.zeros((n, 4), np.float32)
    down = np.zeros((n, 4), np.float32)
    for index in range(1, n):
        up[index] = np.minimum(32.0, np.maximum(0.0, up[index - 1] + z[index] - 0.5))
        down[index] = np.minimum(32.0, np.maximum(0.0, down[index - 1] - z[index] - 0.5))
    return np.column_stack((z, up, down)).reshape(n, 3, 4).transpose(0, 2, 1).reshape(n, 12)


def _shift_schema() -> list[str]:
    return [
        f"shift_g{group}_{name}"
        for group in range(4)
        for name in ("mean_gap", "scale_ratio", "z_gap")
    ]


def transform_shift(raw: np.ndarray) -> np.ndarray:
    """SHIFT: отдельная pre-authorized fast-vs-slow context hypothesis."""
    price = _price_aggregates(raw)
    delta = np.diff(price, axis=0, prepend=price[:1])
    mean32, mean256 = _previous_ema(delta, 32), _previous_ema(delta, 256)
    var32 = _previous_ema((delta - mean32) ** 2, 32)
    var256 = _previous_ema((delta - mean256) ** 2, 256)
    sigma32, sigma256 = np.sqrt(var32), np.sqrt(var256)
    z32 = (delta - mean32) / (sigma32 + EPS)
    z256 = (delta - mean256) / (sigma256 + EPS)
    return (
        np.column_stack(
            ((mean32 - mean256) / (sigma256 + EPS), sigma32 / (sigma256 + EPS), z32 - z256)
        )
        .reshape(len(raw), 3, 4)
        .transpose(0, 2, 1)
        .reshape(len(raw), 12)
        .astype(np.float32, copy=False)
    )


def _hawks_schema() -> list[str]:
    states = [
        f"hawks_i{instrument}_{direction}_tau{tau}"
        for instrument in range(2)
        for direction in ("up", "down")
        for tau in (16, 128, 1024)
    ]
    return states + ["hawks_i0_imbalance_tau128", "hawks_i1_imbalance_tau128"]


def _instrument_prices(raw: np.ndarray) -> np.ndarray:
    group = _price_aggregates(raw)
    return np.column_stack(
        ((group[:, 0] + group[:, 1]) / 2, (group[:, 2] + group[:, 3]) / 2)
    ).astype(np.float32)


def fit_hawks(rows: list[np.ndarray]) -> HawksParams:
    delta = np.concatenate(
        [
            np.abs(np.diff(_instrument_prices(row), axis=0, prepend=_instrument_prices(row)[:1]))
            for row in rows
        ],
        axis=0,
    )
    threshold = np.asarray(
        [
            np.quantile(delta[:, i][delta[:, i] > 0], 0.90) if np.any(delta[:, i] > 0) else 1.0
            for i in range(2)
        ],
        np.float32,
    )
    return HawksParams(np.maximum(threshold, EPS))


def transform_hawks(raw: np.ndarray, params: HawksParams) -> np.ndarray:
    price = _instrument_prices(raw)
    delta = np.diff(price, axis=0, prepend=price[:1])
    n = len(raw)
    result = []
    state128 = []
    for instrument in range(2):
        up = (delta[:, instrument] > params.threshold[instrument]).astype(np.float32)
        down = (delta[:, instrument] < -params.threshold[instrument]).astype(np.float32)
        for direction in (up, down):
            spans = []
            for tau in (16, 128, 1024):
                decay = np.float32(2 ** (-1 / tau))
                h = np.zeros(n, np.float32)
                for index in range(1, n):
                    h[index] = decay * h[index - 1] + direction[index]
                spans.append(h)
                result.append(h)
            state128.append(spans[1])
    imbalance = [
        (state128[i] - state128[i + 1]) / (state128[i] + state128[i + 1] + EPS) for i in (0, 2)
    ]
    return np.column_stack((*result, *imbalance)).astype(np.float32, copy=False)


def _ordent_schema() -> list[str]:
    return [
        f"ordent_g{group}_{name}" for group in range(4) for name in ("entropy", "max_probability")
    ]


def fit_ordent(rows: list[np.ndarray]) -> OrdentParams:
    changes = []
    for raw in rows:
        delta = np.abs(np.diff(_price_aggregates(raw), axis=0))
        changes.append(delta[delta.any(axis=1)])
    values = np.concatenate(changes, axis=0)
    return OrdentParams(np.maximum(np.quantile(values, 0.75, axis=0), EPS).astype(np.float32))


def transform_ordent(raw: np.ndarray, params: OrdentParams) -> np.ndarray:
    """ORDENT: entropy ordinal patterns only in event time."""
    price = _price_aggregates(raw)
    delta = np.diff(price, axis=0, prepend=price[:1])
    n = len(raw)
    result = np.zeros((n, 4, 2), np.float32)
    patterns = [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]
    pattern_id = {pattern: index for index, pattern in enumerate(patterns)}
    for group in range(4):
        events: deque[float] = deque(maxlen=3)
        window: deque[int] = deque(maxlen=256)
        counts = np.zeros(6, np.int32)
        for index, value in enumerate(delta[:, group]):
            if abs(value) > params.threshold[group]:
                events.append(float(value))
                if len(events) == 3:
                    code = pattern_id[tuple(np.argsort(np.asarray(events), kind="stable"))]
                    if len(window) == window.maxlen:
                        counts[window.popleft()] -= 1
                    window.append(code)
                    counts[code] += 1
            if window:
                probability = counts[counts > 0].astype(np.float64) / len(window)
                result[index, group, 0] = float(
                    -(probability * np.log(probability)).sum() / np.log(6.0)
                )
                result[index, group, 1] = float(counts.max() / len(window))
    return result.reshape(n, -1)


def _spread_schema() -> list[str]:
    return [f"spread_pair{pair}_{name}" for pair in range(2) for name in ("beta", "z", "sigma_e")]


def transform_spread(raw: np.ndarray) -> np.ndarray:
    """SPREAD: OLS P0~P1 only on the preceding causal W=256 window."""
    price = _price_aggregates(raw).astype(np.float64)
    n = len(price)
    out = np.zeros((n, 2, 3), np.float32)
    w = 256
    for pair, (left, right) in enumerate(((0, 2), (1, 3))):
        x, y = price[:, left], price[:, right]
        sums = [np.r_[0.0, np.cumsum(value)] for value in (x, y, x * x, y * y, x * y)]
        for t in range(w, n):
            lo, hi = t - w, t
            sx, sy, sx2, sy2, sxy = (value[hi] - value[lo] for value in sums)
            mx, my = sx / w, sy / w
            vx, vy = sx2 / w - mx * mx, sy2 / w - my * my
            cov = sxy / w - mx * my
            if vy <= EPS:
                continue
            beta = cov / (vy + EPS)
            alpha = mx - beta * my
            residual = x[t] - alpha - beta * y[t]
            sigma2 = max(vx - cov * cov / (vy + EPS), 0.0)
            sigma = np.sqrt(sigma2)
            out[t, pair] = (beta, residual / (sigma + EPS), sigma)
    return out.reshape(n, -1)


@dataclass(frozen=True)
class DepletParams:
    threshold: np.ndarray

    def serializable(self) -> dict[str, Any]:
        return {
            "threshold": self.threshold.tolist(),
            "mode": "proxy_normalized_change",
            "ema_scale": 256,
            "ema_event": 64,
        }


def _deplet_schema() -> list[str]:
    return [
        f"deplet_proxy_g{g}_{name}"
        for g in range(4)
        for name in ("depletion", "replenishment", "depletion_ema64", "replenishment_ema64")
    ] + ["deplet_proxy_i0_imbalance", "deplet_proxy_i1_imbalance"]


def fit_deplet(rows: list[np.ndarray]) -> DepletParams:
    changes = np.concatenate(
        [
            np.abs(
                np.diff(
                    np.column_stack([np.median(row[:, group], axis=1) for group in VOLUME_GROUPS]),
                    axis=0,
                )
            )
            for row in rows
        ]
    )
    return DepletParams(np.maximum(np.quantile(changes, 0.90, axis=0), EPS).astype(np.float32))


def transform_deplet(raw: np.ndarray, params: DepletParams) -> np.ndarray:
    """Proxy mode: V_g is signed, so this is normalized change, not queue depth."""
    volume = np.column_stack([np.median(raw[:, group], axis=1) for group in VOLUME_GROUPS]).astype(
        np.float32
    )
    delta = np.diff(volume, axis=0, prepend=volume[:1])
    scale = _previous_ema(np.abs(delta), 256) + EPS
    depletion, replenishment = np.maximum(-delta, 0) / scale, np.maximum(delta, 0) / scale
    hd = _previous_ema((delta < -params.threshold).astype(np.float32), 64)
    hr = _previous_ema((delta > params.threshold).astype(np.float32), 64)
    core = np.stack((depletion, replenishment, hd, hr), axis=2).reshape(len(raw), -1)
    imbalance = np.column_stack(
        (
            (hd[:, 0] - hd[:, 1]) / (hd[:, 0] + hd[:, 1] + EPS),
            (hd[:, 2] - hd[:, 3]) / (hd[:, 2] + hd[:, 3] + EPS),
        )
    )
    return np.column_stack((core, imbalance)).astype(np.float32)


def _detrend_schema() -> list[str]:
    return [f"detrend_g{group}_f64_over_f512" for group in range(4)]


def transform_detrend(raw: np.ndarray) -> np.ndarray:
    """Causal rolling OLS residual RMS ratio, not a DFA exponent."""
    values = _price_aggregates(raw).astype(np.float64)
    n = len(values)
    result = np.zeros((n, 4), np.float32)

    def rms(window: int) -> np.ndarray:
        out = np.zeros((n, 4), np.float64)
        j = np.arange(window, dtype=np.float64)
        sj = j.sum()
        sj2 = (j * j).sum()
        den = window * sj2 - sj * sj
        k = np.arange(n, dtype=np.float64)[:, None]
        sx = np.vstack((np.zeros((1, 4)), np.cumsum(values, axis=0)))
        sx2 = np.vstack((np.zeros((1, 4)), np.cumsum(values * values, axis=0)))
        skx = np.vstack((np.zeros((1, 4)), np.cumsum(k * values, axis=0)))
        for t in range(window - 1, n):
            lo = t - window + 1
            a = sx[t + 1] - sx[lo]
            b = sx2[t + 1] - sx2[lo]
            c = skx[t + 1] - skx[lo] - lo * a
            slope = (window * c - sj * a) / den
            intercept = (a - slope * sj) / window
            sse = (
                b
                - 2 * intercept * a
                - 2 * slope * c
                + window * intercept * intercept
                + 2 * intercept * slope * sj
                + slope * slope * sj2
            )
            out[t] = np.sqrt(np.maximum(sse / window, 0))
        return out

    f64, f512 = rms(64), rms(512)
    valid = np.arange(n) >= 511
    result[valid] = f64[valid] / (f512[valid] + EPS)
    return result


def family_schema(identifier: str, params: Any) -> list[str]:
    if identifier == "PIVOT":
        return _pivot_schema_v1()
    if identifier == "LEVEL":
        return _level_schema_v1()
    if identifier == "BREAK":
        return _break_schema_v1()
    if identifier == "LINES":
        return _lines_schema_v1()
    if identifier == "SHAPE":
        return _shape_schema_v1()
    if identifier == "BOCPD":
        return [
            f"bocpd_g{g}_{n}" for g in range(4) for n in ("p_run_le4", "expected_run", "entropy")
        ]
    if identifier == "MSENT":
        return _msent_schema_v1()
    if identifier == "CROSS":
        return cross_schema()
    if identifier == "STACK":
        return _stack_schema()
    if identifier == "BAND":
        return _band_schema()
    if identifier == "RESID":
        return _resid_schema()
    if identifier == "WAVE":
        return _wave_schema()
    if identifier == "EVAGE":
        return _evage_schema()
    if identifier == "EVFLOW":
        return _evflow_schema()
    if identifier == "LEAD":
        return _lead_schema()
    if identifier == "RECUR":
        return _recur_schema()
    if identifier == "ACF":
        return _acf_schema()
    if identifier == "SURPR":
        return _surpr_schema()
    if identifier == "SHIFT":
        return _shift_schema()
    if identifier == "HAWKS":
        return _hawks_schema()
    if identifier == "ORDENT":
        return _ordent_schema()
    if identifier == "SPREAD":
        return _spread_schema()
    if identifier == "DEPLET":
        return _deplet_schema()
    if identifier == "DETREND":
        return _detrend_schema()
    if identifier == "R01":
        return snapshot.schema("S01")
    if identifier == "R02":
        return structural.schema("E03", params)
    if identifier == "R03":
        return structural.schema("E04", params)
    if identifier == "E04_CONTROL":
        return structural.schema("E04_CONTROL", params)
    if identifier == "R04":
        return snapshot.schema("S02")
    if identifier == "R05":
        return snapshot.schema("E01")
    if identifier == "R06":
        return [
            f"group_pca_price_g{group}_c{component}" for group in range(4) for component in range(4)
        ]
    if identifier == "R12":
        return [
            f"group_pca_volume_g{group}_c{component}"
            for group in range(4)
            for component in range(3)
        ]
    if identifier == "R09":
        return history.schema("T02_ROW")
    if identifier == "R10":
        return history.schema("T05_HAAR")
    if identifier in {"R07", "R08"}:
        return feature_schema("F3" if identifier == "R07" else "F4")[len(FEATURE_COLUMNS) :]
    if identifier == "R11":
        return [
            f"micro4_event_g{group}_{name}"
            for group in range(4)
            for name in ("age", "run", "decayed_count", "magnitude", "signed_change", "ema32")
        ]
    raise KeyError(f"Семейство {identifier} ещё не реализовано")


def fit(identifier: str, rows: list[np.ndarray]) -> Any:
    if identifier == "PIVOT":
        return _fit_extrema_v1(rows, PRICE_GROUPS)
    if identifier in {"LEVEL", "LINES", "BREAK", "SHAPE"}:
        return _fit_extrema_v1(rows, PRICE_GROUPS)
    if identifier == "BOCPD":
        return _fit_bocpd_v1(rows, PRICE_GROUPS)
    if identifier == "MSENT":
        return _fit_msent_v1(rows, PRICE_GROUPS)
    if identifier == "CROSS":
        return fit_cross(rows)
    if identifier == "STACK":
        return fit_stack(rows)
    if identifier == "BAND":
        return None
    if identifier == "RESID":
        return None
    if identifier == "WAVE":
        return None
    if identifier == "EVAGE":
        return fit_evage(rows)
    if identifier == "EVFLOW":
        return fit_evage(rows)
    if identifier == "LEAD":
        return None
    if identifier == "RECUR":
        return None
    if identifier == "ACF":
        return None
    if identifier == "SURPR":
        return None
    if identifier == "SHIFT":
        return None
    if identifier == "HAWKS":
        return fit_hawks(rows)
    if identifier == "ORDENT":
        return fit_ordent(rows)
    if identifier == "SPREAD":
        return None
    if identifier == "DEPLET":
        return fit_deplet(rows)
    if identifier == "DETREND":
        return None
    if identifier == "R01":
        return snapshot.fit(rows)
    if identifier in {"R02", "R03", "E04_CONTROL"}:
        return structural.fit(rows)
    if identifier in {"R04", "R05"}:
        return snapshot.fit(rows)
    if identifier == "R06":
        return _fit_group_pca(rows, PRICE_GROUPS, 4)
    if identifier in {"R09", "R10"}:
        return history.fit(rows)
    if identifier == "R07":
        return None
    if identifier == "R08":
        changes = []
        for raw in rows:
            groups = (
                raw[:, GROUPS["i0_p"][:11]],
                raw[:, GROUPS["i0_p"][11:]],
                raw[:, GROUPS["i1_p"][:11]],
                raw[:, GROUPS["i1_p"][11:]],
            )
            change = np.column_stack(
                [np.r_[0.0, np.diff(value, axis=0).mean(1)] for value in groups]
            ).astype(np.float32)
            changes.append(change)
        value = np.concatenate(changes)
        mean = value.mean(0, dtype=np.float64)
        std = np.maximum(value.std(0, dtype=np.float64), 1e-6)
        # F4 использует только cross_mean/cross_std; остальные поля сохраняются
        # для совместимости исходного FeatureParameters.
        return FeatureParameters(
            np.zeros(44, np.float32),
            np.ones(44, np.float32),
            mean.astype(np.float32),
            std.astype(np.float32),
        )
    if identifier == "R11":
        changes = np.concatenate([np.abs(_delta(raw)) for raw in rows], axis=0)
        return Micro4EventsParams(
            np.maximum(np.quantile(changes, 0.90, axis=0), 1e-6).astype(np.float32)
        )
    if identifier == "R12":
        return _fit_group_pca(rows, VOLUME_GROUPS, 3)
    raise KeyError(f"Семейство {identifier} ещё не реализовано")


def transform(identifier: str, raw: np.ndarray, params: Any) -> np.ndarray:
    if identifier == "PIVOT":
        return _pivot_v1(_price_aggregates_v1(raw, PRICE_GROUPS), params)[0]
    if identifier == "LEVEL":
        return _level_break_v1(_price_aggregates_v1(raw, PRICE_GROUPS), params, False)
    if identifier == "BREAK":
        return _level_break_v1(_price_aggregates_v1(raw, PRICE_GROUPS), params, True)
    if identifier == "LINES":
        return _lines_shape_v1(_price_aggregates_v1(raw, PRICE_GROUPS), params, False)
    if identifier == "SHAPE":
        return _lines_shape_v1(_price_aggregates_v1(raw, PRICE_GROUPS), params, True)
    if identifier == "BOCPD":
        return _bocpd_v1(_price_aggregates_v1(raw, PRICE_GROUPS), params)
    if identifier == "MSENT":
        return _msent_v1(_price_aggregates_v1(raw, PRICE_GROUPS), params)
    if identifier == "CROSS":
        return transform_cross(raw, params)
    if identifier == "STACK":
        return transform_stack(raw, params)
    if identifier == "BAND":
        return transform_band(raw)
    if identifier == "RESID":
        return transform_resid(raw)
    if identifier == "WAVE":
        return transform_wave(raw)
    if identifier == "EVAGE":
        return transform_evage(raw, params)
    if identifier == "EVFLOW":
        return transform_evflow(raw, params)
    if identifier == "LEAD":
        return transform_lead(raw)
    if identifier == "RECUR":
        return transform_recur(raw)
    if identifier == "ACF":
        return transform_acf(raw)
    if identifier == "SURPR":
        return transform_surpr(raw)
    if identifier == "SHIFT":
        return transform_shift(raw)
    if identifier == "HAWKS":
        return transform_hawks(raw, params)
    if identifier == "ORDENT":
        return transform_ordent(raw, params)
    if identifier == "SPREAD":
        return transform_spread(raw)
    if identifier == "DEPLET":
        return transform_deplet(raw, params)
    if identifier == "DETREND":
        return transform_detrend(raw)
    if identifier == "R01":
        return snapshot.transform(raw, "S01", params)
    if identifier == "R02":
        return structural.transform(raw, "E03", params)
    if identifier == "R03":
        return structural.transform(raw, "E04", params)
    if identifier == "E04_CONTROL":
        return structural.transform(raw, "E04_CONTROL", params)
    if identifier == "R04":
        return snapshot.transform(raw, "S02", params)
    if identifier == "R05":
        return snapshot.transform(raw, "E01", params)
    if identifier == "R06":
        return np.column_stack(
            [
                ((raw[:, group] - mean) / scale) @ component.T
                for group, mean, scale, component in zip(
                    PRICE_GROUPS, params.mean, params.scale, params.components
                )
            ]
        ).astype(np.float32)
    if identifier == "R12":
        return np.column_stack(
            [
                ((raw[:, group] - mean) / scale) @ component.T
                for group, mean, scale, component in zip(
                    VOLUME_GROUPS, params.mean, params.scale, params.components
                )
            ]
        ).astype(np.float32)
    if identifier == "R09":
        return history.transform(raw, "T02_ROW", params)
    if identifier == "R10":
        return history.transform(raw, "T05_HAAR", params)
    if identifier == "R07":
        return f_transform(raw, "F3", params)[:, len(FEATURE_COLUMNS) :]
    if identifier == "R08":
        return f_transform(raw, "F4", params)[:, len(FEATURE_COLUMNS) :]
    if identifier == "R11":
        return _micro4_events(raw, params.scale)
    raise KeyError(f"Семейство {identifier} ещё не реализовано")
