"""Canonical-v1 causal engines for the seven unblocked AB-36 families.

Definitions are pinned to commit 2dd2583d722fa5876801d4cc46136098327a6eae.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import lgamma, log, pi
from typing import Any

import numpy as np
from numba import njit, prange
from scipy.special import gammaln

EPS = 1e-6
CAP = 512


def price_aggregates(raw: np.ndarray, groups: tuple[np.ndarray, ...]) -> np.ndarray:
    return np.column_stack([np.median(raw[:, g], axis=1) for g in groups]).astype(np.float64)


@dataclass(frozen=True)
class ExtremumParams:
    floor: np.ndarray

    def serializable(self) -> dict[str, Any]:
        return {
            "canonical_version": "canonical-v1",
            "floor": self.floor.tolist(),
            "ema_alpha": "2/257",
            "detectors": [2, 5, 10],
        }


@dataclass(frozen=True)
class BOCPDParams:
    median: np.ndarray
    scale: np.ndarray

    def serializable(self) -> dict[str, Any]:
        return {
            "canonical_version": "canonical-v1",
            "median": self.median.tolist(),
            "scale": self.scale.tolist(),
            "prior": {"mu": 0, "kappa": 1, "alpha": 2, "beta": 1},
            "hazard": "1/128 r<128; forced r=128",
        }


@dataclass(frozen=True)
class MSentParams:
    sigma: np.ndarray

    def serializable(self) -> dict[str, Any]:
        return {
            "canonical_version": "canonical-v1",
            "sigma": self.sigma.tolist(),
            "rho": (0.2 * self.sigma).tolist(),
            "window": 512,
            "stride": 16,
            "scales": [1, 4, 8],
        }


def fit_extrema(rows: list[np.ndarray], groups: tuple[np.ndarray, ...]) -> ExtremumParams:
    changes = np.concatenate(
        [np.abs(np.diff(price_aggregates(row, groups), axis=0)) for row in rows]
    )
    floor = np.array(
        [
            max(EPS, 0.01 * np.median(changes[:, g][changes[:, g] > 0]))
            if np.any(changes[:, g] > 0)
            else EPS
            for g in range(4)
        ]
    )
    return ExtremumParams(floor)


def fit_bocpd(rows: list[np.ndarray], groups: tuple[np.ndarray, ...]) -> BOCPDParams:
    d = np.concatenate([np.diff(price_aggregates(row, groups), axis=0) for row in rows])
    med = np.median(d, axis=0)
    q = np.quantile(d, [0.25, 0.75], axis=0)
    mad = np.median(np.abs(d - med), axis=0)
    fallback = np.array(
        [
            np.median(np.abs(d[:, g] - med[g])[np.abs(d[:, g] - med[g]) > 0])
            if np.any(np.abs(d[:, g] - med[g]) > 0)
            else 0.0
            for g in range(4)
        ]
    )
    return BOCPDParams(
        med, np.maximum.reduce([((q[1] - q[0]) / 1.349), mad * 1.4826, fallback, np.full(4, EPS)])
    )


def fit_msent(rows: list[np.ndarray], groups: tuple[np.ndarray, ...]) -> MSentParams:
    x = np.concatenate([price_aggregates(row, groups) for row in rows])
    return MSentParams(np.maximum(x.std(axis=0, ddof=0), EPS))


class Pivot:
    """One frozen-threshold directional-change detector."""

    def __init__(self, c: float, floor: float):
        self.c = c
        self.floor = floor
        self.mode = 0
        self.anchor = 0.0
        self.candidate = None
        self.pivots = []

    def reset(self, x: float) -> None:
        self.mode = 0
        self.anchor = x
        self.candidate = None
        self.pivots = []

    def step(self, x: float, t: int, prior: float) -> list[tuple[int, int, int, float, float]]:
        th = self.c * prior
        made = []
        if self.mode == 0:
            if x - self.anchor >= th:
                self.mode = 1
                self.candidate = (x, t, prior, th)
            elif x - self.anchor <= -th:
                self.mode = -1
                self.candidate = (x, t, prior, th)
        elif self.mode == 1:
            v, i, s, h = self.candidate
            if x > v:
                self.candidate = (x, t, prior, self.c * prior)
            elif v - x >= h:
                p = (1, i, t, v, s)
                self.pivots.append(p)
                made.append(p)
                self.mode = -1
                self.candidate = (x, t, prior, self.c * prior)
        else:
            v, i, s, h = self.candidate
            if x < v:
                self.candidate = (x, t, prior, self.c * prior)
            elif x - v >= h:
                p = (-1, i, t, v, s)
                self.pivots.append(p)
                made.append(p)
                self.mode = 1
                self.candidate = (x, t, prior, self.c * prior)
        return made


def pivot_schema() -> list[str]:
    return [
        f"pivot_g{g}_c{c}_{n}"
        for g in range(4)
        for c in (2, 5, 10)
        for n in (
            "amplitude",
            "duration",
            "confirmation_age",
            "direction",
            "valid_swing",
            "valid_last_pivot",
        )
    ]


def transform_pivot(
    x: np.ndarray, params: ExtremumParams
) -> tuple[np.ndarray, list[list[tuple[int, int, int, float, float]]]]:
    n = len(x)
    out = np.zeros((n, 4, 3, 6), np.float32)
    confirmed = [[[] for _ in range(3)] for _ in range(4)]
    for g in range(4):
        scale = 0.0
        detectors = [Pivot(c, float(params.floor[g])) for c in (2, 5, 10)]
        [d.reset(float(x[0, g])) for d in detectors]
        for t in range(n):
            prior = max(scale if t else 0.0, float(params.floor[g]))
            if t:
                for j, d in enumerate(detectors):
                    made = d.step(float(x[t, g]), t, prior)
                    confirmed[g][j].extend(made)
                    ps = d.pivots
                    if ps:
                        last = ps[-1]
                        out[t, g, j, 2] = min(CAP, t - last[2])
                        out[t, g, j, 3] = last[0]
                        out[t, g, j, 5] = 1
                    if len(ps) >= 2:
                        a, b = ps[-2:]
                        out[t, g, j, 0] = min(20, abs(b[3] - a[3]) / prior)
                        out[t, g, j, 1] = min(CAP, b[1] - a[1])
                        out[t, g, j, 4] = 1
            if t:
                scale = scale + (2 / 257) * (abs(float(x[t, g] - x[t - 1, g])) - scale)
    return out.reshape(n, -1), confirmed


def lines_schema() -> list[str]:
    return [
        f"lines_g{g}_{n}"
        for g in range(4)
        for n in (
            "above_u",
            "above_b",
            "width",
            "slope_gap",
            "position",
            "intersection_h",
            "valid_intersection",
            "valid_geometry",
        )
    ]


def shape_schema() -> list[str]:
    return [
        f"shape_g{g}_{n}"
        for g in range(4)
        for n in (
            "h2_h1",
            "h2_h3",
            "h1_h3_abs",
            "duration_ratio",
            "low_slope",
            "above_low_line",
            "valid_shape",
        )
    ]


def transform_lines_shape(x: np.ndarray, params: ExtremumParams, shape: bool) -> np.ndarray:
    n = len(x)
    width = 7 if shape else 8
    out = np.zeros((n, 4, width), np.float32)
    for g in range(4):
        scale = 0.0
        det = Pivot(5, float(params.floor[g]))
        det.reset(float(x[0, g]))
        hi = []
        lo = []
        for t in range(n):
            prior = max(scale if t else 0.0, float(params.floor[g]))
            if t:
                for p in det.step(float(x[t, g]), t, prior):
                    (hi if p[0] > 0 else lo).append(p)
                    del (hi if p[0] > 0 else lo)[:-3]
                if shape:
                    if len(hi) >= 3 and len(lo) >= 2:
                        h1, h2, h3 = hi[-3:]
                        l1, l2 = lo[-2:]
                        if h1[1] < h2[1] < h3[1] and l1[1] < l2[1]:
                            ml = (l2[3] - l1[3]) / (l2[1] - l1[1])
                            b = l2[3] + ml * (t - l2[1])
                            out[t, g] = np.clip(
                                (
                                    (h2[3] - h1[3]) / prior,
                                    (h2[3] - h3[3]) / prior,
                                    abs(h1[3] - h3[3]) / prior,
                                    (h3[1] - h2[1]) / (h2[1] - h1[1]),
                                    ml / prior,
                                    (x[t, g] - b) / prior,
                                    1,
                                ),
                                -20,
                                20,
                            )
                            out[t, g, 3] = max(0, out[t, g, 3])
                            out[t, g, -1] = 1
                elif len(hi) >= 2 and len(lo) >= 2:
                    h1, h2 = hi[-2:]
                    l1, l2 = lo[-2:]
                    mh = (h2[3] - h1[3]) / (h2[1] - h1[1])
                    ml = (l2[3] - l1[3]) / (l2[1] - l1[1])
                    u = h2[3] + mh * (t - h2[1])
                    b = l2[3] + ml * (t - l2[1])
                    w = u - b
                    if w > EPS:
                        vals = [
                            (x[t, g] - u) / prior,
                            (x[t, g] - b) / prior,
                            w / prior,
                            (mh - ml) / prior,
                            (x[t, g] - b) / w,
                            0,
                            0,
                            1,
                        ]
                        if ml > mh:
                            h = w / (ml - mh)
                            if 0 < h <= CAP:
                                vals[5] = h
                                vals[6] = 1
                        out[t, g] = np.clip(vals, -20, 20)
                        out[t, g, 5] = min(CAP, out[t, g, 5])
                        out[t, g, 6:] = vals[6:]
            if t:
                scale += (2 / 257) * (abs(float(x[t, g] - x[t - 1, g])) - scale)
    return out.reshape(n, -1)


def level_schema() -> list[str]:
    return [
        f"level_g{g}_{n}"
        for g in range(4)
        for n in (
            "dist_above",
            "dist_below",
            "valid_above",
            "valid_below",
            "touch_count",
            "touch_age",
            "last_bounce",
            "break_count",
            "valid_nearest",
        )
    ]


def break_schema() -> list[str]:
    return [
        f"break_g{g}_{n}"
        for g in range(4)
        for n in (
            "side",
            "overshoot",
            "age",
            "active_valid",
            "failed_any",
            "rejection_max",
            "break_any",
            "active_count",
        )
    ]


class Zone:
    def __init__(self, ident: int, c: float, b: float, t: int):
        self.ident, self.c, self.b, self.last = ident, c, b, t
        self.merges = 1
        self.touches = 0
        self.last_touch = -1
        self.armed = False
        self.bounce = None
        self.bounce_t = -1
        self.breaks = 0
        self.inside = False
        self.outside = 0
        self.break_armed = True
        self.bounce_wait = False
        self.side = 0
        self.start = -1
        self.extreme = 0.0
        self.strong = False
        self.visited = False

    def update(self, x: float, t: int) -> tuple[float, float, int, int]:
        q = x - self.c
        inside = abs(q) <= self.b
        failed = reject = strong = 0.0
        if abs(q) > 1.5 * self.b:
            self.armed = True
        if inside and self.armed:
            self.touches += 1
            self.last_touch = t
            self.armed = False
            self.bounce_wait = True
        elif self.bounce_wait and abs(q) >= 2 * self.b:
            self.bounce = np.clip(q / self.b, -20, 20)
            self.bounce_t = t
            self.bounce_wait = False
        elif inside:
            self.bounce_wait = False
        s = 1 if q > 1.5 * self.b else (-1 if q < -1.5 * self.b else 0)
        if self.inside and s:
            self.outside = 1
            self.outside_side = s
        elif s and self.outside and s == self.outside_side:
            self.outside += 1
        elif not s:
            self.outside = 0
        if self.outside >= 4 and self.break_armed:
            self.breaks += 1
            self.break_armed = False
            strong = 1
        if inside:
            self.break_armed = True
        if inside:
            self.visited = True
        # BREAK excursion state uses C±b boundary and a preceding inside row.
        if self.side == 0 and self.visited and self.inside:
            if q > self.b:
                self.side = 1
                self.start = t
                self.extreme = x
                self.visited = False
            elif q < -self.b:
                self.side = -1
                self.start = t
                self.extreme = x
                self.visited = False
        elif self.side:
            self.extreme = max(self.extreme, x) if self.side > 0 else min(self.extreme, x)
            if (self.side > 0 and x <= self.c + self.b) or (self.side < 0 and x >= self.c - self.b):
                den = max(
                    abs(self.extreme - (self.c + self.b if self.side > 0 else self.c - self.b)), EPS
                )
                reject = np.clip(
                    (self.extreme - x if self.side > 0 else x - self.extreme) / den, 0, 20
                )
                failed = 1
                self.side = 0
            elif t - self.start >= CAP:
                self.side = 0
        self.inside = inside
        return failed, reject, strong, int(self.side != 0)


def transform_level_break(x: np.ndarray, params: ExtremumParams, want_break: bool) -> np.ndarray:
    n = len(x)
    width = 8 if want_break else 9
    out = np.zeros((n, 4, width), np.float32)
    for g in range(4):
        scale = 0.0
        det = Pivot(5, float(params.floor[g]))
        det.reset(float(x[0, g]))
        zones = []
        nextid = 0
        for t in range(n):
            prior = max(scale if t else 0.0, float(params.floor[g]))
            failed = []
            rejects = []
            strong = []
            active = []
            if t:
                for p in det.step(float(x[t, g]), t, prior):
                    value = p[3]
                    candidates = [z for z in zones if abs(value - z.c) <= max(2 * p[4], EPS)]
                    if candidates:
                        z = min(candidates, key=lambda z: (abs(value - z.c), z.ident))
                        z.merges += 1
                        z.last = t
                    else:
                        if len(zones) >= 8:
                            zones.pop(
                                min(
                                    range(len(zones)), key=lambda i: (zones[i].last, zones[i].ident)
                                )
                            )
                        z = Zone(nextid, value, max(2 * p[4], EPS), t)
                        nextid += 1
                        zones.append(z)
                for z in zones:
                    f, r, s, a = z.update(float(x[t, g]), t)
                    failed.append(f)
                    rejects.append(r)
                    strong.append(s)
                    if a:
                        active.append(z)
                if want_break:
                    z = min(active, key=lambda z: (abs(x[t, g] - z.c), z.ident)) if active else None
                    if z:
                        over = (
                            max(0, (z.extreme - (z.c + z.b)) / z.b)
                            if z.side > 0
                            else max(0, ((z.c - z.b) - z.extreme) / z.b)
                        )
                        out[t, g, :4] = (z.side, min(20, over), min(CAP, t - z.start), 1)
                    out[t, g, 4:] = (
                        max(failed, default=0),
                        max(rejects, default=0),
                        max(strong, default=0),
                        len(active),
                    )
                else:
                    above = [z for z in zones if z.c >= x[t, g]]
                    below = [z for z in zones if z.c <= x[t, g]]
                    near = (
                        min(zones, key=lambda z: (abs(x[t, g] - z.c), z.ident)) if zones else None
                    )
                    if above:
                        z = min(above, key=lambda z: (z.c, z.ident))
                        out[t, g, 0:3] = ((x[t, g] - z.c) / z.b, 0, 1)
                    if below:
                        z = max(below, key=lambda z: (z.c, -z.ident))
                        out[t, g, 1] = (x[t, g] - z.c) / z.b
                        out[t, g, 3] = 1
                    if near:
                        out[t, g, 4:] = (
                            min(CAP, near.touches),
                            min(CAP, t - near.last_touch) if near.last_touch >= 0 else 0,
                            near.bounce or 0,
                            min(CAP, near.breaks),
                            1,
                        )
            if t:
                scale += (2 / 257) * (abs(float(x[t, g] - x[t - 1, g])) - scale)
    return out.reshape(n, -1)


def _student_logpdf(z: float, mu: float, kappa: float, alpha: float, beta: float) -> float:
    df = 2 * alpha
    scale = np.sqrt(beta * (kappa + 1) / (alpha * kappa))
    q = (z - mu) / scale
    return (
        lgamma((df + 1) / 2)
        - lgamma(df / 2)
        - 0.5 * log(df * pi)
        - log(scale)
        - ((df + 1) / 2) * log(1 + q * q / df)
    )


def _nig(z: float, mu: float, k: float, a: float, b: float) -> tuple[float, float, float, float]:
    kk = k + 1
    return ((k * mu + z) / kk, kk, a + 0.5, b + 0.5 * (k / kk) * (z - mu) ** 2)


_BOCPD_RUN_LENGTHS = np.arange(129, dtype=np.float64)
_BOCPD_K = _BOCPD_RUN_LENGTHS + 2.0
_BOCPD_A = 2.0 + 0.5 * (_BOCPD_RUN_LENGTHS + 1.0)
_BOCPD_DF = 2.0 * _BOCPD_A
_BOCPD_SCALE_FACTOR = (_BOCPD_K + 1.0) / (_BOCPD_A * _BOCPD_K)
_BOCPD_LOG_NORM = (
    gammaln((_BOCPD_DF + 1.0) / 2.0)
    - gammaln(_BOCPD_DF / 2.0)
    - 0.5 * np.log(_BOCPD_DF * pi)
    - 0.5 * np.log(_BOCPD_SCALE_FACTOR)
)
_BOCPD_POWER = (_BOCPD_DF + 1.0) / 2.0
_BOCPD_LOG_HAZARD = np.r_[np.full(128, log(1 / 128)), 0.0]
_BOCPD_LOG_GROWTH = log(127 / 128)
_BOCPD_FRESH_DF = 4.0
_BOCPD_FRESH_LOG_NORM = (
    gammaln((_BOCPD_FRESH_DF + 1.0) / 2.0)
    - gammaln(_BOCPD_FRESH_DF / 2.0)
    - 0.5 * log(_BOCPD_FRESH_DF * pi)
)
_BOCPD_FRESH_POWER = (_BOCPD_FRESH_DF + 1.0) / 2.0


def _logsumexp_rows(value: np.ndarray) -> np.ndarray:
    maximum = np.max(value, axis=1)
    return maximum + np.log(np.exp(value - maximum[:, None]).sum(axis=1))


class BOCPDBatchState:
    """Exact canonical-v1 posterior for an arbitrary number of scalar streams.

    NumPy executes all run-length-state loops in compiled ufunc kernels.  The
    only Python loop left in batch transforms is the causal time loop.
    """

    def __init__(self, streams: int):
        self.streams = streams
        self.initialized = False
        self.lp = np.full((streams, 129), -np.inf, dtype=np.float64)
        self.mu = np.zeros((streams, 129), dtype=np.float64)
        self.beta = np.ones((streams, 129), dtype=np.float64)

    def step(self, z: np.ndarray) -> np.ndarray:
        z = np.asarray(z, dtype=np.float64).reshape(self.streams)
        if not self.initialized:
            self.lp[:, 0] = 0.0
            self.mu[:, 0] = z / 2.0
            self.beta[:, 0] = 1.0 + 0.25 * z * z
            self.initialized = True
            result = np.zeros((self.streams, 3), dtype=np.float64)
            result[:, 0] = 1.0
            return result

        delta = z[:, None] - self.mu[:, :128]
        beta = self.beta[:, :128]
        ell = (
            _BOCPD_LOG_NORM[:128]
            - 0.5 * np.log(beta)
            - _BOCPD_POWER[:128]
            * np.log1p(delta * delta / (beta * _BOCPD_SCALE_FACTOR[:128] * _BOCPD_DF[:128]))
        )
        fresh = _BOCPD_FRESH_LOG_NORM - _BOCPD_FRESH_POWER * np.log1p(z * z / _BOCPD_FRESH_DF)
        lw = np.full_like(self.lp, -np.inf)
        lw[:, 0] = fresh + _logsumexp_rows(self.lp + _BOCPD_LOG_HAZARD)
        lw[:, 1:] = self.lp[:, :128] + _BOCPD_LOG_GROWTH + ell
        self.lp = lw - _logsumexp_rows(lw)[:, None]

        old_k = _BOCPD_K[:128]
        new_k = old_k + 1.0
        next_mu = np.empty_like(self.mu)
        next_beta = np.empty_like(self.beta)
        next_mu[:, 0] = z / 2.0
        next_beta[:, 0] = 1.0 + 0.25 * z * z
        next_mu[:, 1:] = (old_k * self.mu[:, :128] + z[:, None]) / new_k
        next_beta[:, 1:] = beta + 0.5 * (old_k / new_k) * delta * delta
        self.mu = next_mu
        self.beta = next_beta

        probability = np.exp(self.lp)
        entropy_terms = np.zeros_like(probability)
        np.multiply(probability, self.lp, out=entropy_terms, where=probability > 0)
        return np.column_stack(
            (
                probability[:, :5].sum(axis=1),
                probability @ _BOCPD_RUN_LENGTHS,
                -entropy_terms.sum(axis=1),
            )
        )


@njit(cache=True)
def _bocpd_compiled(
    levels: np.ndarray,
    median: np.ndarray,
    scale: np.ndarray,
    emit_index: np.ndarray,
    output_size: int,
    log_norm: np.ndarray,
    power: np.ndarray,
    scale_factor: np.ndarray,
    degrees: np.ndarray,
) -> np.ndarray:
    batch, length, _ = levels.shape
    streams = batch * 4
    output = np.empty((batch, output_size, 4, 3), dtype=np.float32)
    lp = np.full((streams, 129), -np.inf, dtype=np.float64)
    mu = np.zeros((streams, 129), dtype=np.float64)
    beta = np.ones((streams, 129), dtype=np.float64)
    next_lp = np.empty_like(lp)
    next_mu = np.empty_like(mu)
    next_beta = np.empty_like(beta)
    z_values = np.empty(streams, dtype=np.float64)
    for t in range(length):
        for b_ix in range(batch):
            for group in range(4):
                stream = b_ix * 4 + group
                difference = 0.0 if t == 0 else levels[b_ix, t, group] - levels[b_ix, t - 1, group]
                z = (difference - median[group]) / scale[group]
                z_values[stream] = min(20.0, max(-20.0, z))
        if t == 0:
            for stream in range(streams):
                z = z_values[stream]
                lp[stream, 0] = 0.0
                mu[stream, 0] = z / 2.0
                beta[stream, 0] = 1.0 + 0.25 * z * z
        else:
            for stream in range(streams):
                z = z_values[stream]
                maximum = -np.inf
                for r in range(129):
                    candidate = lp[stream, r] + (0.0 if r == 128 else log(1.0 / 128.0))
                    maximum = max(maximum, candidate)
                total = 0.0
                for r in range(129):
                    candidate = lp[stream, r] + (0.0 if r == 128 else log(1.0 / 128.0))
                    total += np.exp(candidate - maximum)
                fresh = _BOCPD_FRESH_LOG_NORM - _BOCPD_FRESH_POWER * np.log1p(
                    z * z / _BOCPD_FRESH_DF
                )
                next_lp[stream, 0] = fresh + maximum + np.log(total)
                maximum = next_lp[stream, 0]
                for r in range(128):
                    delta = z - mu[stream, r]
                    ell = (
                        log_norm[r]
                        - 0.5 * np.log(beta[stream, r])
                        - power[r]
                        * np.log1p(delta * delta / (beta[stream, r] * scale_factor[r] * degrees[r]))
                    )
                    value = lp[stream, r] + _BOCPD_LOG_GROWTH + ell
                    next_lp[stream, r + 1] = value
                    maximum = max(maximum, value)
                total = 0.0
                for r in range(129):
                    total += np.exp(next_lp[stream, r] - maximum)
                normalizer = maximum + np.log(total)
                for r in range(129):
                    next_lp[stream, r] -= normalizer
                next_mu[stream, 0] = z / 2.0
                next_beta[stream, 0] = 1.0 + 0.25 * z * z
                for r in range(128):
                    old_k = r + 2.0
                    new_k = old_k + 1.0
                    delta = z - mu[stream, r]
                    next_mu[stream, r + 1] = (old_k * mu[stream, r] + z) / new_k
                    next_beta[stream, r + 1] = (
                        beta[stream, r] + 0.5 * (old_k / new_k) * delta * delta
                    )
            lp, next_lp = next_lp, lp
            mu, next_mu = next_mu, mu
            beta, next_beta = next_beta, beta
        destination = emit_index[t]
        if destination >= 0:
            for b_ix in range(batch):
                for group in range(4):
                    stream = b_ix * 4 + group
                    short_probability = 0.0
                    expectation = 0.0
                    entropy = 0.0
                    for r in range(129):
                        probability = np.exp(lp[stream, r])
                        if r <= 4:
                            short_probability += probability
                        expectation += r * probability
                        if probability > 0.0:
                            entropy -= probability * lp[stream, r]
                    output[b_ix, destination, group, 0] = short_probability
                    output[b_ix, destination, group, 1] = expectation
                    output[b_ix, destination, group, 2] = entropy
    return output


def transform_bocpd_batch(
    levels: np.ndarray, params: BOCPDParams, emit_steps: np.ndarray | None = None
) -> np.ndarray:
    """Transform ``(batch,time,4)`` levels with one shared causal time loop."""
    levels = np.asarray(levels, dtype=np.float64)
    if levels.ndim != 3 or levels.shape[2] != 4:
        raise ValueError("BOCPD batch input must have shape (batch,time,4)")
    batch, length, _ = levels.shape
    steps = (
        np.arange(length, dtype=np.int64)
        if emit_steps is None
        else np.asarray(emit_steps, dtype=np.int64)
    )
    if np.any(steps < 0) or np.any(steps >= length) or np.any(np.diff(steps) <= 0):
        raise ValueError("emit_steps must be unique, increasing and inside the sequence")
    emit_index = np.full(length, -1, dtype=np.int64)
    emit_index[steps] = np.arange(len(steps), dtype=np.int64)
    output = _bocpd_compiled(
        levels,
        np.asarray(params.median, dtype=np.float64),
        np.asarray(params.scale, dtype=np.float64),
        emit_index,
        len(steps),
        _BOCPD_LOG_NORM,
        _BOCPD_POWER,
        _BOCPD_SCALE_FACTOR,
        _BOCPD_DF,
    )
    return output.reshape(batch, len(steps), 12)


def transform_bocpd(x: np.ndarray, params: BOCPDParams) -> np.ndarray:
    return transform_bocpd_batch(np.asarray(x)[None, :, :], params)[0]


def msent_schema() -> list[str]:
    return [
        f"msent_g{g}_tau{tau}_{name}"
        for g in range(4)
        for tau in (1, 4, 8)
        for name in ("entropy", "valid")
    ]


def _matches(template: np.ndarray, others: np.ndarray, rho: float) -> np.ndarray:
    return np.max(np.abs(others - template), axis=1) <= rho


def _templates(y: np.ndarray, size: int, count: int) -> np.ndarray:
    return np.lib.stride_tricks.sliding_window_view(y, size, axis=1)[:, :count, :]


def _pair_counts(templates: np.ndarray, rho: np.ndarray, block: int = 32) -> np.ndarray:
    streams, count, _ = templates.shape
    result = np.zeros(streams, dtype=np.int64)
    columns = np.arange(count)[None, :]
    for begin in range(0, count, block):
        end = min(count, begin + block)
        rows = np.arange(begin, end)[:, None]
        distance = np.max(
            np.abs(templates[:, begin:end, None, :] - templates[:, None, :, :]), axis=-1
        )
        result += np.sum((distance <= rho[:, None, None]) & (columns > rows), axis=(1, 2))
    return result


class RollingSampEnBatch:
    """Exact A/B pair-count maintenance for multiple independent streams."""

    def __init__(self, y: np.ndarray, rho: np.ndarray):
        self.y = np.asarray(y, dtype=np.float64).copy()
        self.rho = np.asarray(rho, dtype=np.float64).reshape(len(self.y))
        self.n = self.y.shape[1] - 2
        self.b = _pair_counts(_templates(self.y, 2, self.n), self.rho)
        self.a = _pair_counts(_templates(self.y, 3, self.n), self.rho)

    @staticmethod
    def _edge_contribution(
        templates: np.ndarray, rho: np.ndarray, k: int, removing: bool
    ) -> np.ndarray:
        count = templates.shape[1]
        if removing:
            selected = templates[:, :k]
            row_indices = np.arange(k)[:, None]
            mask = np.arange(count)[None, :] > row_indices
        else:
            selected = templates[:, count - k :]
            row_indices = np.arange(count - k, count)[:, None]
            mask = np.arange(count)[None, :] < row_indices
        distance = np.max(np.abs(selected[:, :, None, :] - templates[:, None, :, :]), axis=-1)
        return np.sum((distance <= rho[:, None, None]) & mask[None, :, :], axis=(1, 2))

    def advance(self, added: np.ndarray) -> None:
        added = np.asarray(added, dtype=np.float64)
        k = added.shape[1]
        if k <= 0 or k >= self.n:
            raise ValueError("invalid rolling Sample Entropy advance")
        old2 = _templates(self.y, 2, self.n)
        old3 = _templates(self.y, 3, self.n)
        self.b -= self._edge_contribution(old2, self.rho, k, True)
        self.a -= self._edge_contribution(old3, self.rho, k, True)
        self.y = np.concatenate((self.y[:, k:], added), axis=1)
        new2 = _templates(self.y, 2, self.n)
        new3 = _templates(self.y, 3, self.n)
        self.b += self._edge_contribution(new2, self.rho, k, False)
        self.a += self._edge_contribution(new3, self.rho, k, False)

    def value(self) -> tuple[np.ndarray, np.ndarray]:
        valid = (self.a > 0) & (self.b > 0)
        entropy = np.zeros(len(self.y), dtype=np.float64)
        entropy[valid] = -np.log(self.a[valid] / self.b[valid])
        return entropy, valid.astype(np.float64)


class RollingSampEn:
    """Backward-compatible scalar facade used by independent oracle tests."""

    def __init__(self, y: np.ndarray, rho: float):
        self._batch = RollingSampEnBatch(np.asarray(y)[None, :], np.asarray([rho]))

    @property
    def y(self) -> np.ndarray:
        return self._batch.y[0]

    @property
    def a(self) -> int:
        return int(self._batch.a[0])

    @property
    def b(self) -> int:
        return int(self._batch.b[0])

    def advance(self, added: np.ndarray) -> None:
        self._batch.advance(np.asarray(added)[None, :])

    def value(self) -> tuple[float, float, float, int]:
        entropy, valid = self._batch.value()
        return float(entropy[0]), float(self.a), float(self.b), int(valid[0])


@njit(cache=True, inline="always")
def _chebyshev_match_ring(
    y: np.ndarray, head: int, count: int, left: int, right: int, size: int, rho: float
) -> bool:
    """Chebyshev match of logical templates in a circular coarse buffer."""
    for offset in range(size):
        left_index = (head + left + offset) % count
        right_index = (head + right + offset) % count
        if abs(y[left_index] - y[right_index]) > rho:
            return False
    return True


@njit(cache=True, parallel=True, nogil=True)
def _msent_compiled(
    levels: np.ndarray, sigma: np.ndarray, steps: np.ndarray, refresh_steps: np.ndarray
) -> np.ndarray:
    batch, _, _ = levels.shape
    refresh_values = np.zeros((batch, len(refresh_steps), 4, 3, 2), dtype=np.float32)
    tasks = batch * 4 * 3
    for task in prange(tasks):
        scale_index = task % 3
        remainder = task // 3
        group = remainder % 4
        batch_index = remainder // 4
        tau = 1 if scale_index == 0 else (4 if scale_index == 1 else 8)
        coarse_count = 512 // tau
        template_count = coarse_count - 2
        advance_count = 16 // tau
        tolerance = 0.2 * sigma[group]
        coarse = np.empty(coarse_count, dtype=np.float64)
        first_t = refresh_steps[0]
        window_start = first_t - 511
        for coarse_index in range(coarse_count):
            total = 0.0
            for offset in range(tau):
                total += levels[batch_index, window_start + coarse_index * tau + offset, group]
            coarse[coarse_index] = total / tau
        count_a = 0
        count_b = 0
        head = 0
        for left in range(template_count - 1):
            for right in range(left + 1, template_count):
                if _chebyshev_match_ring(coarse, head, coarse_count, left, right, 2, tolerance):
                    count_b += 1
                if _chebyshev_match_ring(coarse, head, coarse_count, left, right, 3, tolerance):
                    count_a += 1
        for refresh_index, t in enumerate(refresh_steps):
            if refresh_index > 0:
                # Discard every pair that contains one of the outgoing templates.
                # Pairs between surviving templates retain their exact counts.
                for left in range(advance_count):
                    for right in range(left + 1, template_count):
                        if _chebyshev_match_ring(
                            coarse, head, coarse_count, left, right, 2, tolerance
                        ):
                            count_b -= 1
                        if _chebyshev_match_ring(
                            coarse, head, coarse_count, left, right, 3, tolerance
                        ):
                            count_a -= 1
                head = (head + advance_count) % coarse_count
                raw_start = t - 15
                for added_index in range(advance_count):
                    total = 0.0
                    for offset in range(tau):
                        total += levels[
                            batch_index,
                            raw_start + added_index * tau + offset,
                            group,
                        ]
                    # Logical tail of the ring; no O(N) shift is performed.
                    coarse[(head + coarse_count - advance_count + added_index) % coarse_count] = (
                        total / tau
                    )
                for left in range(template_count - advance_count, template_count):
                    for right in range(left):
                        if _chebyshev_match_ring(
                            coarse, head, coarse_count, left, right, 2, tolerance
                        ):
                            count_b += 1
                        if _chebyshev_match_ring(
                            coarse, head, coarse_count, left, right, 3, tolerance
                        ):
                            count_a += 1
            if count_a > 0 and count_b > 0:
                refresh_values[batch_index, refresh_index, group, scale_index, 0] = -log(
                    count_a / count_b
                )
                refresh_values[batch_index, refresh_index, group, scale_index, 1] = 1.0
    output = np.zeros((batch, len(steps), 4, 3, 2), dtype=np.float32)
    for step_index in prange(len(steps)):
        step = steps[step_index]
        if step >= 511:
            refresh_index = (step - 511) // 16
            for batch_index in range(batch):
                for group in range(4):
                    for scale_index in range(3):
                        output[batch_index, step_index, group, scale_index, 0] = refresh_values[
                            batch_index, refresh_index, group, scale_index, 0
                        ]
                        output[batch_index, step_index, group, scale_index, 1] = refresh_values[
                            batch_index, refresh_index, group, scale_index, 1
                        ]
    return output


def transform_msent_batch(
    levels: np.ndarray, params: MSentParams, emit_steps: np.ndarray | None = None
) -> np.ndarray:
    levels = np.asarray(levels, dtype=np.float64)
    if levels.ndim != 3 or levels.shape[2] != 4:
        raise ValueError("MSENT batch input must have shape (batch,time,4)")
    batch, length, _ = levels.shape
    steps = (
        np.arange(length, dtype=np.int64)
        if emit_steps is None
        else np.asarray(emit_steps, dtype=np.int64)
    )
    if np.any(steps < 0) or np.any(steps >= length) or np.any(np.diff(steps) <= 0):
        raise ValueError("emit_steps must be unique, increasing and inside the sequence")
    refresh_steps = np.arange(511, length, 16, dtype=np.int64)
    if len(refresh_steps) == 0:
        return np.zeros((batch, len(steps), 24), dtype=np.float32)
    output = _msent_compiled(
        levels,
        np.asarray(params.sigma, dtype=np.float64),
        steps,
        refresh_steps,
    )
    return output.reshape(batch, len(steps), 24)


def transform_msent(x: np.ndarray, params: MSentParams) -> np.ndarray:
    return transform_msent_batch(np.asarray(x)[None, :, :], params)[0]
