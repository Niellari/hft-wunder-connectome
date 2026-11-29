"""Independent pinned research formulas for boosting regression tests.

B252: commit 3265122701903e2733d9b67f3c995ac90cc499d5.
MICRO4: commit 4ec03527f5ab36a04a3582a16d12a18ea6670021.
Selected original definitions; no imports from the implementation under test.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import lgamma, log, pi
from typing import Any

import numpy as np

gammaln = np.vectorize(lgamma)
EPS = np.float32(1e-6)
FEATURE_COLUMNS = [
    f"i{i}_{g}{j}"
    for i in range(2)
    for g, n in (("p", 22), ("v", 22), ("dp", 4), ("dv", 4))
    for j in range(n)
] + [f"a{i}" for i in range(8)]
LAGS = (1, 4, 16, 64)
EMA_SPANS = (4, 16, 64)


def feature_groups() -> dict[str, np.ndarray]:
    def indices(prefix: str) -> np.ndarray:
        return np.asarray(
            [i for i, name in enumerate(FEATURE_COLUMNS) if name.startswith(prefix)], dtype=np.int64
        )

    return {
        "i0_p": indices("i0_p"),
        "i1_p": indices("i1_p"),
        "i0_v_bid": np.asarray([FEATURE_COLUMNS.index(f"i0_v{i}") for i in range(11)]),
        "i0_v_ask": np.asarray([FEATURE_COLUMNS.index(f"i0_v{i}") for i in range(11, 22)]),
        "i1_v_bid": np.asarray([FEATURE_COLUMNS.index(f"i1_v{i}") for i in range(11)]),
        "i1_v_ask": np.asarray([FEATURE_COLUMNS.index(f"i1_v{i}") for i in range(11, 22)]),
        "v": indices("i0_v").tolist() + indices("i1_v").tolist(),
        "trade": indices("i0_dp").tolist()
        + indices("i0_dv").tolist()
        + indices("i1_dp").tolist()
        + indices("i1_dv").tolist(),
    }


GROUPS = feature_groups()

PRICE = np.concatenate((GROUPS["i0_p"], GROUPS["i1_p"]))

VOLUME_TRADE = np.concatenate((GROUPS["v"], GROUPS["trade"]))

PRICE_GROUPS = (GROUPS["i0_p"][:11], GROUPS["i0_p"][11:], GROUPS["i1_p"][:11], GROUPS["i1_p"][11:])

VOLUME_GROUPS = (GROUPS["i0_v_bid"], GROUPS["i0_v_ask"], GROUPS["i1_v_bid"], GROUPS["i1_v_ask"])


def causal_ema(x: np.ndarray, span: int) -> np.ndarray:
    """EMA at t uses changes up to t, reset for every independent sequence."""
    alpha = np.float32(2.0 / (span + 1.0))
    d = delta(x, 1)
    out = np.empty_like(d, dtype=np.float32)
    state = np.zeros(d.shape[1], dtype=np.float32)
    for row in range(len(d)):
        state = alpha * d[row] + (1.0 - alpha) * state
        out[row] = state
    return out


def feature_schema(feature_set: str) -> list[str]:
    raw = list(FEATURE_COLUMNS)
    if feature_set == "F0":
        return raw
    if feature_set == "F1":
        return (
            raw
            + [f"p_z_{name}" for name in np.asarray(FEATURE_COLUMNS)[PRICE]]
            + [f"p_resid_{name}" for name in np.asarray(FEATURE_COLUMNS)[PRICE]]
        )
    if feature_set in ("F2", "F2-PD", "F2-P", "F2-VT"):
        price_names = np.asarray(FEATURE_COLUMNS)[PRICE]
        vt_names = np.asarray(FEATURE_COLUMNS)[VOLUME_TRADE]
        price_delta = [f"p_delta_{lag}_{name}" for lag in LAGS for name in price_names]
        price_ema = [f"p_ema_{span}_{name}" for span in EMA_SPANS for name in price_names]
        vt_delta = [f"vt_delta_{lag}_{name}" for lag in (4, 16) for name in vt_names]
        vt_ema = [f"vt_ema_{span}_{name}" for span in (4, 16) for name in vt_names]
        if feature_set == "F2-PD":
            return raw + price_delta
        if feature_set == "F2-P":
            return raw + price_delta + price_ema
        if feature_set == "F2-VT":
            return raw + vt_delta + vt_ema
        return raw + price_delta + price_ema + vt_delta + vt_ema
    if feature_set == "F3":
        names = [
            f"volume_{side}_{stat}"
            for side in ("i0_bid", "i0_ask", "i1_bid", "i1_ask")
            for stat in ("mean", "std", "range", "q25", "q75", "update_share")
        ]
        names += [f"volume_delta_{name}" for name in names]
        names += [
            f"trade_{instrument}_{stat}"
            for instrument in ("i0", "i1")
            for stat in ("dp_mean", "dp_std", "dp_range", "dv_mean", "dv_std", "dv_range")
        ]
        names += [f"trade_delta_{name}" for name in names[48:]]
        return raw + names
    if feature_set == "F4":
        names = [
            f"price_change_z_{instrument}_{side}"
            for instrument in ("i0", "i1")
            for side in ("bid", "ask")
        ]
        return (
            raw
            + names
            + [
                f"cross_{kind}_{lag}_{side}"
                for lag in LAGS
                for side in ("bid", "ask")
                for kind in ("difference", "product")
            ]
        )
    raise ValueError(feature_set)


GROUPS["v"] = np.asarray(GROUPS["v"])
GROUPS["trade"] = np.asarray(GROUPS["trade"])


def _price_aggregates(raw: np.ndarray) -> np.ndarray:
    """Четыре P_g: медианы четырёх price-like групп, без будущих строк."""
    return np.column_stack([np.median(raw[:, group], axis=1) for group in B_PRICE_GROUPS]).astype(
        np.float32
    )


@dataclass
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


def _ema_current(value: np.ndarray, span: int) -> np.ndarray:
    alpha = np.float32(2.0 / (span + 1.0))
    state = np.zeros(value.shape[1], np.float32)
    result = np.empty_like(value, np.float32)
    for index, row in enumerate(value):
        state = (1.0 - alpha) * state + alpha * row
        result[index] = state
    return result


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


def price_aggregates(raw: np.ndarray, groups: tuple[np.ndarray, ...]) -> np.ndarray:
    return np.column_stack([np.median(raw[:, g], axis=1) for g in groups]).astype(np.float64)


@dataclass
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


A_PRICE = PRICE.copy()
A_VT = VOLUME_TRADE.copy()
B_PRICE_GROUPS = PRICE_GROUPS
B_VOLUME_GROUPS = VOLUME_GROUPS

PRICE = np.r_[np.arange(0, 22), np.arange(52, 74)]

OTHER = np.setdiff1d(np.arange(112), PRICE)

GROUPS = (np.arange(0, 22), np.arange(22, 44), np.arange(52, 74), np.arange(74, 96))


def delta(x: np.ndarray, lag: int) -> np.ndarray:
    result = np.zeros_like(x, dtype=np.float32)
    result[lag:] = x[lag:] - x[:-lag]
    return result


def ema_delta(x: np.ndarray, span: int) -> np.ndarray:
    alpha = np.float32(2 / (span + 1))
    result = np.empty_like(x, dtype=np.float32)
    state = np.zeros(x.shape[1], dtype=np.float32)
    for row_ix, row in enumerate(delta(x, 1)):
        state = alpha * row + (1 - alpha) * state
        result[row_ix] = state
    return result


def f2(raw: np.ndarray) -> np.ndarray:
    price, other = raw[:, PRICE], raw[:, OTHER]
    return np.column_stack(
        (
            raw,
            *(delta(price, lag) for lag in (1, 4, 16, 64)),
            *(ema_delta(price, span) for span in (4, 16, 64)),
            *(delta(other, lag) for lag in (4, 16)),
            *(ema_delta(other, span) for span in (4, 16)),
        )
    ).astype(np.float32)


@dataclass
class State:
    means: list[np.ndarray]
    components: list[np.ndarray]
    event_scale: np.ndarray

    def serializable(self) -> dict[str, object]:
        return {
            "means": [x.tolist() for x in self.means],
            "components": [x.tolist() for x in self.components],
            "event_scale": self.event_scale.tolist(),
        }


def fit_state(rows: list[np.ndarray]) -> State:
    sample = np.concatenate(rows)
    means, components = [], []
    for group in GROUPS:
        values = sample[:, group].astype(np.float64)
        mean = values.mean(0)
        _, _, right = np.linalg.svd(values - mean, full_matrices=False)
        means.append(mean.astype(np.float32))
        components.append(right[:4].astype(np.float32))
    changes = np.abs(np.diff(sample, axis=0))
    scale = np.maximum(np.quantile(changes, 0.90, axis=0), 1e-6).astype(np.float32)
    return State(means, components, scale)


def pca_features(raw: np.ndarray, state: State) -> np.ndarray:
    return np.column_stack(
        [
            (raw[:, group] - mean) @ component.T
            for group, mean, component in zip(GROUPS, state.means, state.components)
        ]
    ).astype(np.float32)


def event_features(raw: np.ndarray, state: State) -> np.ndarray:
    absolute_delta = np.abs(delta(raw, 1))
    changed = absolute_delta > state.event_scale
    groups = []
    for group in GROUPS:
        event = changed[:, group].mean(1)
        magnitude = absolute_delta[:, group].mean(1)
        signed = delta(raw[:, group], 1).mean(1)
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
                (age, run, count, magnitude, signed, ema_delta(signed[:, None], 32)[:, 0])
            )
        )
    return np.column_stack(groups).astype(np.float32)


def a192(raw, names):
    # Archived F2-660 source formula, selecting by its ordered schema.
    columns = (
        FEATURE_COLUMNS
        + [f"p_delta_{h}_{FEATURE_COLUMNS[j]}" for h in (1, 4, 16, 64) for j in A_PRICE]
        + [f"p_ema_{h}_{FEATURE_COLUMNS[j]}" for h in (4, 16, 64) for j in A_PRICE]
        + [f"vt_delta_{h}_{FEATURE_COLUMNS[j]}" for h in (4, 16) for j in A_VT]
        + [f"vt_ema_{h}_{FEATURE_COLUMNS[j]}" for h in (4, 16) for j in A_VT]
    )
    matrix = np.column_stack(
        (
            raw,
            *(delta(raw[:, A_PRICE], h) for h in (1, 4, 16, 64)),
            *(causal_ema(raw[:, A_PRICE], h) for h in (4, 16, 64)),
            *(delta(raw[:, A_VT], h) for h in (4, 16)),
            *(causal_ema(raw[:, A_VT], h) for h in (4, 16)),
        )
    )
    return matrix[:, [columns.index(name) for name in names]]


def b252(raw, names, params):
    levels = price_aggregates(raw, B_PRICE_GROUPS)
    changes = np.vstack((np.zeros((1, 4)), np.diff(levels, axis=0)))
    posterior = BOCPDBatchState(4)
    b = np.asarray(
        [
            posterior.step(
                (row - np.asarray(params["bocpd"]["median"])) / np.asarray(params["bocpd"]["scale"])
            ).reshape(12)
            for row in changes
        ],
        np.float32,
    )
    pca = []
    for key, groups in (("volume_pca", B_VOLUME_GROUPS), ("price_pca", B_PRICE_GROUPS)):
        p = params[key]
        pca.append(
            np.column_stack(
                [
                    ((raw[:, g] - np.asarray(m, np.float32)) / np.asarray(s, np.float32))
                    @ np.asarray(c, np.float32).T
                    for g, m, s, c in zip(groups, p["mean"], p["scale"], p["components"])
                ]
            )
        )
    return np.column_stack(
        (
            a192(raw, names),
            transform_resid(raw),
            transform_lead(raw),
            transform_detrend(raw),
            b,
            *pca,
        )
    ).astype(np.float32)
