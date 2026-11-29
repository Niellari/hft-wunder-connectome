"""Causal tabular boosting; native estimators are imported only when needed."""

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import isfinite

import numpy as np

from .base import BaseModel, BasePredictor, PredictionBatch


@dataclass(frozen=True)
class BoostingTrainingConfig:
    """Training settings independent of the recurrent PyTorch training loop."""

    rounds: int = 300
    learning_rate: float = 0.05099941750366501
    device: str = "cuda"
    seed: int = 42
    threads: int = 4
    max_train_batches: int | None = 512
    rows_per_batch: int | None = 1024
    early_stopping_rounds: int | None = None
    validation_sample_batches: int = 32
    validation_sample_seed: int = 42
    log_every_rounds: int = 10

    def __post_init__(self):
        for name in (
            "rounds",
            "threads",
            "validation_sample_batches",
            "seed",
            "validation_sample_seed",
            "log_every_rounds",
            "max_train_batches",
            "rows_per_batch",
            "early_stopping_rounds",
        ):
            value = getattr(self, name)
            if value is None and name in {
                "max_train_batches",
                "rows_per_batch",
                "early_stopping_rounds",
            }:
                continue
            minimum = 0 if name in {"seed", "validation_sample_seed", "log_every_rounds"} else 1
            if type(value) is not int or value < minimum:
                raise ValueError(f"invalid {name}")
        if self.rows_per_batch is not None and self.rows_per_batch > 19901:
            raise ValueError("rows_per_batch must not exceed 19901")
        if (
            type(self.learning_rate) not in (int, float)
            or not isfinite(self.learning_rate)
            or self.learning_rate <= 0
        ):
            raise ValueError("learning_rate must be finite and positive")
        if (
            not isinstance(self.device, str)
            or re.fullmatch(r"cpu|cuda(?::\d+)?", self.device) is None
        ):
            raise ValueError("device must be cpu, cuda or cuda:N")

    @classmethod
    def from_config(cls, config: Mapping):
        return cls(**dict(config))


class A192FeatureState:
    """Self-contained NumPy causal F2 subset, also bundled into solution.py."""

    @staticmethod
    def canonical_columns():
        return [
            f"i{i}_{g}{j}"
            for i in range(2)
            for g, n in (("p", 22), ("v", 22), ("dp", 4), ("dv", 4))
            for j in range(n)
        ] + [f"a{i}" for i in range(8)]

    def __init__(self, feature_names):
        columns = self.canonical_columns()
        if (
            isinstance(feature_names, (str, bytes))
            or not feature_names
            or any(not isinstance(name, str) for name in feature_names)
            or len(set(feature_names)) != len(feature_names)
        ):
            raise ValueError("feature_names must be a nonempty unique ordered schema")
        self.feature_names = tuple(feature_names)
        raw, ema, delta = [], [], []
        for position, name in enumerate(feature_names):
            if name in columns:
                raw.append((position, columns.index(name)))
                continue
            parts = name.split("_", 3)
            if len(parts) != 4 or parts[2] not in {"4", "16", "64"}:
                raise ValueError(f"invalid feature {name!r}")
            family, horizon, source = "_".join(parts[:2]), int(parts[2]), parts[3]
            if source not in columns:
                raise ValueError(f"unknown feature source {source!r}")
            price = source.startswith(("i0_p", "i1_p"))
            vt = source.startswith(("i0_v", "i1_v", "i0_dp", "i1_dp", "i0_dv", "i1_dv"))
            if family == "p_ema" and price:
                ema.append((position, columns.index(source), horizon))
            elif family == "vt_ema" and vt and horizon in (4, 16):
                ema.append((position, columns.index(source), horizon))
            elif family == "vt_delta" and vt and horizon in (4, 16):
                delta.append((position, columns.index(source), horizon))
            else:
                raise ValueError(f"invalid feature {name!r}")
        self.raw_positions = np.asarray([p for p, _ in raw], dtype=np.int64)
        self.raw_sources = np.asarray([s for _, s in raw], dtype=np.int64)
        self.ema_positions = np.asarray([p for p, _, _ in ema], dtype=np.int64)
        self.ema_sources = np.asarray([s for _, s, _ in ema], dtype=np.int64)
        self.alpha = np.asarray([2 / (h + 1) for _, _, h in ema], dtype=np.float32)
        self.delta_positions = np.asarray([p for p, _, _ in delta], dtype=np.int64)
        self.delta_sources = np.asarray([s for _, s, _ in delta], dtype=np.int64)
        self.delta_lags = np.asarray([h for _, _, h in delta], dtype=np.int64)
        self.reset()

    def reset(self):
        self.history = np.zeros((16, 112), dtype=np.float32)
        self.average = np.zeros(len(self.ema_sources), dtype=np.float32)
        self.count = self.position = 0

    def update(self, features):
        current = np.asarray(features, dtype=np.float32)
        if current.shape != (112,) or not np.isfinite(current).all():
            raise ValueError("expected 112 finite features")
        output = np.empty(len(self.feature_names), dtype=np.float32)
        output[self.raw_positions] = current[self.raw_sources]
        change = (
            current[self.ema_sources] - self.history[(self.position - 1) % 16, self.ema_sources]
            if self.count
            else np.zeros_like(self.average)
        )
        self.average = self.alpha * change + (np.float32(1) - self.alpha) * self.average
        output[self.ema_positions] = self.average
        difference = (
            current[self.delta_sources]
            - self.history[(self.position - self.delta_lags) % 16, self.delta_sources]
        )
        output[self.delta_positions] = np.where(self.count >= self.delta_lags, difference, 0)
        if not np.isfinite(output).all():
            raise ValueError("nonfinite generated features")
        self.history[self.position] = current
        self.position = (self.position + 1) % 16
        self.count += 1
        return output

    def transform(self, features):
        values = np.asarray(features, dtype=np.float32)
        if values.ndim != 2 or values.shape[1] != 112 or not np.isfinite(values).all():
            raise ValueError("expected [N,112] finite features")
        output = np.empty((len(values), len(self.feature_names)), np.float32)
        for i, row in enumerate(values):
            output[i] = self.update(row)
        return output


def boosting_feature_names(recipe: str) -> tuple[str, ...]:
    """Return the fixed ordered schema of a supported feature recipe."""
    from pathlib import Path

    from omegaconf import OmegaConf

    if recipe not in ("a192-v1", "b252-v1", "micro4-b-v1"):
        raise ValueError("unknown boosting feature recipe")
    base = tuple(
        OmegaConf.load(Path(__file__).parents[1] / "configs/models/boosting/v1.yaml").feature_names
    )
    if _schema_hash(base) != "8b05e802a50e0db1148dddcd1e0d5d42a3e669250635278fcb301c87743d3d2c":
        raise ValueError("modified frozen A-192 schema")
    if recipe == "a192-v1":
        return base
    if recipe == "b252-v1":
        return base + tuple(
            [f"resid_g{g}_z{s}" for g in range(4) for s in (32, 256)]
            + [
                f"lead_pair{p}_{n}"
                for p in range(2)
                for n in ("best_signed_rho", "best_lag", "directional_abs_gap", "valid")
            ]
            + [f"detrend_g{g}_f64_over_f512" for g in range(4)]
            + [
                f"bocpd_g{g}_{n}"
                for g in range(4)
                for n in ("p_run_le4", "expected_run", "entropy")
            ]
            + [f"group_pca_volume_g{g}_c{c}" for g in range(4) for c in range(3)]
            + [f"group_pca_price_g{g}_c{c}" for g in range(4) for c in range(4)]
        )
    columns = A192FeatureState.canonical_columns()
    price = list(range(22)) + list(range(52, 74))
    other = [j for j in range(112) if j not in price]
    return tuple(
        columns
        + [f"p_delta_{h}_{columns[j]}" for h in (1, 4, 16, 64) for j in price]
        + [f"p_ema_{h}_{columns[j]}" for h in (4, 16, 64) for j in price]
        + [f"other_delta_{h}_{columns[j]}" for h in (4, 16) for j in other]
        + [f"other_ema_{h}_{columns[j]}" for h in (4, 16) for j in other]
        + [f"micro4_pca_g{g}_c{c}" for g in range(4) for c in range(4)]
        + [
            f"micro4_event_g{g}_{n}"
            for g in range(4)
            for n in ("age", "run", "decayed_count", "magnitude", "signed_change", "ema32")
        ]
    )


class BoostingFeatureState:
    """Bounded NumPy feature history shared by native and deployed prediction."""

    SCHEMA_HASHES = {
        "b252-v1": "045c016447ebb3b827acef085a338f03201dca7765925dfb532f9973d30bd19a",
        "micro4-b-v1": "72f32f9f150e1eec11d911881411ca3acf98e75d8c7b31d544abdde6ff58d2bc",
    }

    @staticmethod
    def groups(kind: str) -> list[np.ndarray]:
        starts = (0, 11, 52, 63) if kind == "price" else (22, 33, 74, 85)
        if kind == "micro4":
            return [np.arange(j, j + 22) for j in (0, 22, 52, 74)]
        return [np.arange(j, j + 11) for j in starts]

    def __init__(self, recipe: str, feature_names: list[str] | tuple[str, ...], parameters: dict):
        self.recipe = recipe
        self.feature_names = tuple(feature_names)
        if recipe not in ("b252-v1", "micro4-b-v1"):
            raise ValueError("unknown feature recipe")
        width = 252 if recipe == "b252-v1" else 732
        if len(self.feature_names) != width or len(set(self.feature_names)) != width:
            raise ValueError("invalid feature schema")
        schema_hash = hashlib.sha256(
            json.dumps(list(self.feature_names), separators=(",", ":")).encode()
        ).hexdigest()
        if schema_hash != self.SCHEMA_HASHES[recipe]:
            raise ValueError("invalid frozen feature schema")
        self.parameters = self.validate_parameters(recipe, parameters)
        if recipe == "b252-v1":
            self.base = A192FeatureState(self.feature_names[:192])
        self.price = np.r_[0:22, 52:74]
        self.other = np.setdiff1d(np.arange(112), self.price)
        if recipe == "micro4-b-v1":
            # Calibration is fixed for the lifetime of this feature generator.
            self._micro4_groups = self.groups("micro4")
            self._micro4_means = np.asarray(self.parameters["means"], np.float32)
            self._micro4_components = np.asarray(self.parameters["components"], np.float32)
            self._micro4_event_scale = np.asarray(self.parameters["event_scale"], np.float32)
            self._micro4_buffer = np.empty(732, np.float32)
        self.reset()

    @staticmethod
    def validate_parameters(recipe: str, parameters: dict) -> dict:
        if not isinstance(parameters, dict):
            raise ValueError("invalid feature parameters")

        def array(value, shape, positive=False):
            raw = np.asarray(value)
            if raw.dtype.kind not in "fiu" or raw.shape != shape:
                raise ValueError("invalid feature parameter shape/type")
            result = np.asarray(value, dtype=np.float64)
            if not np.isfinite(result).all() or (positive and np.any(result <= 0)):
                raise ValueError("invalid feature parameter values")
            return result

        if recipe == "micro4-b-v1":
            if set(parameters) != {"means", "components", "event_scale"}:
                raise ValueError("invalid MICRO4 parameter fields")
            array(parameters["means"], (4, 22))
            array(parameters["components"], (4, 4, 22))
            array(parameters["event_scale"], (112,), True)
        elif recipe == "b252-v1":
            if set(parameters) != {"bocpd", "price_pca", "volume_pca"}:
                raise ValueError("invalid B252 parameter fields")
            p = parameters["bocpd"]
            if not isinstance(p, dict) or set(p) != {"median", "scale"}:
                raise ValueError("invalid BOCPD parameters")
            array(p["median"], (4,))
            array(p["scale"], (4,), True)
            for key, count in (("price_pca", 4), ("volume_pca", 3)):
                p = parameters[key]
                if not isinstance(p, dict) or set(p) != {"mean", "scale", "components"}:
                    raise ValueError("invalid PCA parameters")
                array(p["mean"], (4, 11))
                array(p["scale"], (4, 11), True)
                array(p["components"], (4, count, 11))
        else:
            raise ValueError("unknown feature recipe")
        # Copy and normalize to JSON primitives, severing caller-owned aliases.
        return json.loads(json.dumps(parameters, allow_nan=False))

    def reset(self) -> None:
        self.history = np.zeros((512, 112), np.float32)
        self.levels = np.zeros((512, 4), np.float64)
        self.detrend_prefix = np.zeros((513, 3, 4), np.float64)
        self.deltas = np.zeros((272, 4), np.float32)
        self.count = 0
        self.averages = {h: np.zeros(112, np.float32) for h in (4, 16, 64)}
        self.residual_mean = {h: np.zeros(4, np.float32) for h in (32, 256)}
        self.residual_energy = {h: np.zeros(4, np.float32) for h in (32, 256)}
        self.event_age = np.zeros(4, np.float32)
        self.event_run = np.zeros(4, np.float32)
        self.event_count = np.zeros(4, np.float64)
        self.event_signed = np.zeros(4, np.float32)
        self.event_ema = np.zeros(4, np.float32)
        if self.recipe == "b252-v1":
            self.base.reset()
            self._init_bocpd()

    def _init_bocpd(self):
        from math import lgamma, pi

        r = np.arange(129, dtype=np.float64)
        self.bk = r + 2
        self.ba = 2 + 0.5 * (r + 1)
        self.bdf = 2 * self.ba
        self.bscale = (self.bk + 1) / (self.ba * self.bk)
        self.bnorm = (
            np.array([lgamma(x) for x in (self.bdf + 1) / 2])
            - np.array([lgamma(x) for x in self.bdf / 2])
            - 0.5 * np.log(self.bdf * pi)
            - 0.5 * np.log(self.bscale)
        )
        self.bfresh = lgamma(2.5) - lgamma(2) - 0.5 * np.log(4 * pi)
        self.blp = np.full((4, 129), -np.inf)
        self.bmu = np.zeros((4, 129))
        self.bbeta = np.ones((4, 129))

    @staticmethod
    def _logsum(value):
        maximum = value.max(axis=1)
        return maximum + np.log(np.exp(value - maximum[:, None]).sum(axis=1))

    def _bocpd(self, change):
        p = self.parameters["bocpd"]
        z = (change - np.asarray(p["median"])) / np.asarray(p["scale"])
        if not self.count:
            self.blp[:, 0] = 0
            self.bmu[:, 0] = z / 2
            self.bbeta[:, 0] = 1 + 0.25 * z * z
            return np.tile([1.0, 0.0, 0.0], (4, 1)).ravel()
        d = z[:, None] - self.bmu[:, :128]
        beta = self.bbeta[:, :128]
        ell = (
            self.bnorm[:128]
            - 0.5 * np.log(beta)
            - ((self.bdf[:128] + 1) / 2)
            * np.log1p(d * d / (beta * self.bscale[:128] * self.bdf[:128]))
        )
        lw = np.empty_like(self.blp)
        hazard = np.r_[np.full(128, np.log(1 / 128)), 0.0]
        lw[:, 0] = self.bfresh - 2.5 * np.log1p(z * z / 4) + self._logsum(self.blp + hazard)
        lw[:, 1:] = self.blp[:, :128] + np.log(127 / 128) + ell
        self.blp = lw - self._logsum(lw)[:, None]
        self.bmu[:, 1:] = (self.bk[:128] * self.bmu[:, :128] + z[:, None]) / (self.bk[:128] + 1)
        self.bbeta[:, 1:] = beta + 0.5 * (self.bk[:128] / (self.bk[:128] + 1)) * d * d
        self.bmu[:, 0] = z / 2
        self.bbeta[:, 0] = 1 + 0.25 * z * z
        prob = np.exp(self.blp)
        ent = np.zeros_like(prob)
        np.multiply(prob, self.blp, out=ent, where=prob > 0)
        return np.column_stack((prob[:, :5].sum(1), prob @ np.arange(129), -ent.sum(1))).ravel()

    def _pca(self, current, key, kind):
        p = self.parameters[key]
        return np.concatenate(
            [
                ((current[g] - np.asarray(m, np.float32)) / np.asarray(s, np.float32))
                @ np.asarray(c, np.float32).T
                for g, m, s, c in zip(self.groups(kind), p["mean"], p["scale"], p["components"])
            ]
        )

    def _lead(self):
        out = []
        n = min(self.count + 1, 272)
        ds = self.deltas[(np.arange(self.count + 1 - n, self.count + 1)) % 272]
        for left, right in ((0, 2), (1, 3)):
            directions = []
            for source, target in ((right, left), (left, right)):
                correlations = []
                for lag in (1, 2, 4, 8, 16):
                    if self.count + 1 < 256 + lag:
                        correlations.append(0.0)
                        continue
                    x, y = ds[-256 - lag : -lag, source], ds[-256:, target]
                    sx, sy = x.sum(dtype=np.float64), y.sum(dtype=np.float64)
                    vx = (x * x).sum(dtype=np.float64) - sx * sx / 256
                    vy = (y * y).sum(dtype=np.float64) - sy * sy / 256
                    cov = (x * y).sum(dtype=np.float64) - sx * sy / 256
                    correlations.append(
                        cov / np.sqrt(max(vx * vy, 1e-6)) if vx > 1e-6 and vy > 1e-6 else 0.0
                    )
                correlations = np.asarray(correlations, dtype=np.float32)
                best = int(np.argmax(np.abs(correlations)))
                directions.append((correlations[best], (1, 2, 4, 8, 16)[best]))
            out.extend(
                (
                    directions[0][0],
                    directions[0][1],
                    abs(directions[0][0]) - abs(directions[1][0]),
                    float(self.count >= 271),
                )
            )
        return out

    def _detrend(self):
        if self.count < 511:
            return np.zeros(4)
        rms = []
        for w in (64, 512):
            lo = self.count - w + 1
            difference = self.detrend_prefix[(self.count + 1) % 513] - self.detrend_prefix[lo % 513]
            a, b, c = difference[0], difference[1], difference[2] - lo * difference[0]
            j = np.arange(w, dtype=np.float64)
            sj, sj2 = j.sum(), (j * j).sum()
            slope = (w * c - sj * a) / (w * sj2 - sj * sj)
            intercept = (a - slope * sj) / w
            sse = (
                b
                - 2 * intercept * a
                - 2 * slope * c
                + w * intercept * intercept
                + 2 * intercept * slope * sj
                + slope * slope * sj2
            )
            rms.append(np.sqrt(np.maximum(sse / w, 0)))
        return rms[0] / (rms[1] + np.float32(1e-6))

    def update(self, features: np.ndarray) -> np.ndarray:
        current = np.asarray(features, np.float32)
        if current.shape != (112,) or not np.isfinite(current).all():
            raise ValueError("expected 112 finite features")
        previous = self.history[(self.count - 1) % 512]
        change = current - previous if self.count else np.zeros(112, np.float32)
        for h in self.averages:
            alpha = np.float32(2 / (h + 1))
            self.averages[h] = alpha * change + (np.float32(1) - alpha) * self.averages[h]
        if self.recipe == "micro4-b-v1":
            buffer = self._micro4_buffer
            buffer[:112] = current
            position = 112
            for h in (1, 4, 16, 64):
                target = buffer[position : position + 44]
                if self.count >= h:
                    target[:] = (
                        current[self.price] - self.history[(self.count - h) % 512, self.price]
                    )
                else:
                    target.fill(0)
                position += 44
            for h in (4, 16, 64):
                buffer[position : position + 44] = self.averages[h][self.price]
                position += 44
            for h in (4, 16):
                target = buffer[position : position + 68]
                if self.count >= h:
                    target[:] = (
                        current[self.other] - self.history[(self.count - h) % 512, self.other]
                    )
                else:
                    target.fill(0)
                position += 68
            for h in (4, 16):
                buffer[position : position + 68] = self.averages[h][self.other]
                position += 68
            groups = self._micro4_groups
            for g, m, c in zip(groups, self._micro4_means, self._micro4_components):
                buffer[position : position + 4] = (current[g] - m) @ c.T
                position += 4
            signed = np.asarray([change[g].mean() for g in groups], np.float32)
            alpha = np.float32(2 / 33)
            self.event_ema = (
                alpha * (signed - self.event_signed if self.count else np.zeros(4, np.float32))
                + (np.float32(1) - alpha) * self.event_ema
            )
            for i, g in enumerate(groups):
                hit = (np.abs(change[g]) > self._micro4_event_scale[g]).mean() > 0.25
                self.event_age[i] = 0 if hit else (self.event_age[i] + 1 if self.count else 0)
                self.event_run[i] = self.event_run[i] + 1 if hit and self.count else float(hit)
                self.event_count[i] = 0.95 * self.event_count[i] + float(hit)
                buffer[position : position + 6] = (
                    self.event_age[i],
                    self.event_run[i],
                    self.event_count[i],
                    np.abs(change[g]).mean(),
                    signed[i],
                    self.event_ema[i],
                )
                position += 6
            self.event_signed = signed
            # Keep each returned row independent of future updates and resets.
            result = buffer.copy()
        else:
            level = np.asarray([np.median(current[g]) for g in self.groups("price")], np.float32)
            oldlevel = self.levels[(self.count - 1) % 512].copy()
            self.levels[self.count % 512] = level
            numeric_level = level.astype(np.float64)
            self.detrend_prefix[(self.count + 1) % 513] = self.detrend_prefix[
                self.count % 513
            ] + np.stack((numeric_level, numeric_level * numeric_level, self.count * numeric_level))
            self.deltas[self.count % 272] = level - oldlevel.astype(np.float32) if self.count else 0
            residual = []
            for h in (32, 256):
                alpha = np.float32(2 / (h + 1))
                self.residual_mean[h] = (np.float32(1) - alpha) * self.residual_mean[
                    h
                ] + alpha * level
                r = level - self.residual_mean[h]
                self.residual_energy[h] = (np.float32(1) - alpha) * self.residual_energy[
                    h
                ] + alpha * r * r
                residual.append(r / (np.sqrt(self.residual_energy[h]) + np.float32(1e-6)))
            parts = [
                self.base.update(current),
                np.stack(residual, axis=1).ravel(),
                self._lead(),
                self._detrend(),
                self._bocpd(level.astype(np.float64) - oldlevel if self.count else np.zeros(4)),
                self._pca(current, "volume_pca", "volume"),
                self._pca(current, "price_pca", "price"),
            ]
            result = np.concatenate([np.asarray(p, np.float32).ravel() for p in parts])
        if not np.isfinite(result).all():
            raise ValueError("nonfinite generated features")
        self.history[self.count % 512] = current
        self.count += 1
        return result

    def transform(self, features: np.ndarray) -> np.ndarray:
        values = np.asarray(features, np.float32)
        if values.ndim != 2 or values.shape[1] != 112 or not np.isfinite(values).all():
            raise ValueError("expected [N,112] finite features")
        if self.recipe == "micro4-b-v1":
            return self._transform_micro4(values)
        return np.asarray([self.update(row) for row in values], np.float32).reshape(
            len(values), len(self.feature_names)
        )

    def _transform_micro4(self, values: np.ndarray) -> np.ndarray:
        """Compute a chunk with the same arithmetic and final state as update."""
        size = len(values)
        output = np.empty((size, 732), np.float32)
        if not size:
            return output
        count = self.count
        output[:, :112] = values
        prefix = min(count, 64)
        history = self.history[np.arange(count - prefix, count) % 512]
        extended = np.concatenate((history, values))
        for columns, horizons, position in (
            (self.price, (1, 4, 16, 64), 112),
            (self.other, (4, 16), 420),
        ):
            for lag in horizons:
                width = len(columns)
                target = output[:, position : position + width]
                target.fill(0)
                start = max(0, lag - count)
                if start < size:
                    target[start:] = (
                        values[start:, columns]
                        - extended[prefix + start - lag : prefix + size - lag, columns]
                    )
                position += width
        changes = np.empty_like(values)
        changes[0] = values[0] - self.history[(count - 1) % 512] if count else 0
        changes[1:] = values[1:] - values[:-1]
        averages = {}
        for horizon, price_position in ((4, 288), (16, 332), (64, 376)):
            alpha = np.float32(2 / (horizon + 1))
            scaled = alpha * changes
            average = self.averages[horizon]
            for i in range(size):
                average = scaled[i] + (np.float32(1) - alpha) * average
                output[i, price_position : price_position + 44] = average[self.price]
                if horizon != 64:
                    offset = 556 if horizon == 4 else 624
                    output[i, offset : offset + 68] = average[self.other]
            averages[horizon] = average
        signed = np.empty((size, 4), np.float32)
        magnitude = np.empty_like(signed)
        hits = np.empty((size, 4), bool)
        for group, (columns, mean, components) in enumerate(
            zip(self._micro4_groups, self._micro4_means, self._micro4_components)
        ):
            group_changes = np.ascontiguousarray(changes[:, columns])
            signed[:, group] = group_changes.mean(axis=1)
            magnitude[:, group] = np.abs(group_changes).mean(axis=1)
            hits[:, group] = (np.abs(group_changes) > self._micro4_event_scale[columns]).mean(
                axis=1
            ) > 0.25
            centered = np.ascontiguousarray(values[:, columns] - mean)
            output[:, 692 + group * 4 : 696 + group * 4] = (centered[:, None, :] @ components.T)[
                :, 0, :
            ]
        alpha = np.float32(2 / 33)
        events = output[:, 708:].reshape(size, 4, 6)
        age, run, event_count = self.event_age, self.event_run, self.event_count
        event_signed, event_ema = self.event_signed, self.event_ema
        for i in range(size):
            event_ema = (
                alpha * (signed[i] - event_signed if count + i else np.zeros(4, np.float32))
                + (np.float32(1) - alpha) * event_ema
            )
            age = np.where(hits[i], 0, age + 1 if count + i else 0).astype(np.float32)
            run = np.where(hits[i], run + 1 if count + i else 1, 0).astype(np.float32)
            event_count = 0.95 * event_count + hits[i]
            events[i, :, 0] = age
            events[i, :, 1] = run
            events[i, :, 2] = event_count
            events[i, :, 3] = magnitude[i]
            events[i, :, 4] = signed[i]
            events[i, :, 5] = event_ema
            event_signed = signed[i].copy()
        if not np.isfinite(output).all():
            # Replay from the untouched initial state to preserve both the
            # original failure position and its partially updated statistics.
            return np.asarray([self.update(row) for row in values], np.float32)
        self.averages.update(averages)
        self.event_age, self.event_run, self.event_count = age, run, event_count
        self.event_signed, self.event_ema = event_signed, event_ema
        retained = min(size, 512)
        indices = (count + np.arange(size - retained, size)) % 512
        self.history[indices] = values[-retained:]
        self.count += size
        self._micro4_buffer[:] = output[-1]
        return output


def fit_boosting_features(recipe: str, source, steps: np.ndarray, calibration: Mapping) -> dict:
    """Fit recipe parameters on selected training batches, never validation."""
    import tempfile

    if recipe == "a192-v1":
        return {}
    if recipe not in ("b252-v1", "micro4-b-v1"):
        raise ValueError("unknown boosting feature recipe")
    selected = []
    with tempfile.TemporaryFile() as deltas:
        count = 0
        for index, batch in enumerate(source):
            if recipe == "micro4-b-v1" and index >= calibration["max_train_batches"]:
                break
            raw = np.asarray(batch.features, np.float32)
            if raw.ndim != 2 or raw.shape[1] != 112 or len(raw) <= 99 or not np.isfinite(raw).all():
                raise ValueError("invalid calibration batch")
            sampled = (
                steps
                if recipe == "b252-v1"
                else np.linspace(99, len(raw) - 1, calibration["rows_per_batch"], dtype=np.int64)
            )
            selected.append(raw[sampled].copy())
            if recipe == "b252-v1":
                level = np.column_stack(
                    [np.median(raw[:, g], axis=1) for g in BoostingFeatureState.groups("price")]
                ).astype(np.float64)
                change = np.diff(level, axis=0)
                deltas.write(change.tobytes())
                count += len(change)
            del raw
        if not selected:
            raise ValueError("no training rows for feature calibration")
        sample = np.concatenate(selected)
        del selected
        if recipe == "micro4-b-v1":
            means, components = [], []
            for g in BoostingFeatureState.groups("micro4"):
                v = sample[:, g].astype(np.float64)
                mean = v.mean(0)
                _, _, right = np.linalg.svd(v - mean, full_matrices=False)
                if len(right) < 4:
                    raise ValueError("MICRO4 PCA requires at least four calibration rows")
                means.append(mean.astype(np.float32).tolist())
                components.append(right[:4].astype(np.float32).tolist())
            scale = np.maximum(
                np.quantile(np.abs(np.diff(sample, axis=0)), 0.9, axis=0), 1e-6
            ).astype(np.float32)
            result = dict(means=means, components=components, event_scale=scale.tolist())
        else:
            result = {}
            for key, kind, n in (("price_pca", "price", 4), ("volume_pca", "volume", 3)):
                means, scales, components = [], [], []
                for g in BoostingFeatureState.groups(kind):
                    v = sample[:, g].astype(np.float64)
                    mean = v.mean(0)
                    scale = np.sqrt(np.maximum(v.var(0), 1e-6))
                    z = (v - mean) / scale
                    _, vectors = np.linalg.eigh(z.T @ z / max(len(z) - 1, 1))
                    means.append(mean.astype(np.float32).tolist())
                    scales.append(scale.astype(np.float32).tolist())
                    components.append(vectors[:, -n:].T[::-1].astype(np.float32).tolist())
                result[key] = dict(mean=means, scale=scales, components=components)
            deltas.flush()
            d = np.memmap(deltas, dtype=np.float64, mode="r", shape=(count, 4))
            median = np.median(d, axis=0)
            q = np.quantile(d, [0.25, 0.75], axis=0)
            mad = np.median(np.abs(d - median), axis=0)
            fallback = []
            for g in range(4):
                nonzero = np.abs(d[:, g] - median[g])
                nonzero = nonzero[nonzero > 0]
                fallback.append(np.median(nonzero) if len(nonzero) else 0.0)
            scale = np.maximum.reduce(
                ((q[1] - q[0]) / 1.349, mad * 1.4826, np.asarray(fallback), np.full(4, 1e-6))
            )
            result["bocpd"] = dict(median=median.tolist(), scale=scale.tolist())
            del d
    return BoostingFeatureState.validate_parameters(recipe, result)


def _parameter_hash(parameters):
    return hashlib.sha256(
        json.dumps(parameters, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def _schema_hash(names: Sequence[str]) -> str:
    return hashlib.sha256(json.dumps(list(names), separators=(",", ":")).encode()).hexdigest()


def _native_library():
    import sys

    if sys.version_info < (3, 12):
        raise RuntimeError("Native XGBoost requires the separate Python >=3.12 environment")
    try:
        import xgboost as xgb
    except ImportError as error:
        raise RuntimeError(
            "Install project dependencies in the Python >=3.12 boosting environment"
        ) from error
    return xgb


def _preflight_device(xgb, device):
    if device == "cpu":
        return
    import ctypes
    import os

    if not xgb.build_info().get("USE_CUDA"):
        raise ValueError("requested CUDA but this XGBoost build has no CUDA support")
    try:
        driver = ctypes.CDLL("nvcuda.dll" if os.name == "nt" else "libcuda.so.1")
        count = ctypes.c_int()
        if driver.cuInit(0) != 0 or driver.cuDeviceGetCount(ctypes.byref(count)) != 0:
            raise ValueError("requested CUDA device is unavailable")
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        available = count.value if visible is None else min(count.value, len(visible.split(",")))
        ordinal = int(device.split(":")[1]) if ":" in device else 0
        if visible in ("", "-1") or ordinal >= available:
            raise ValueError("requested CUDA device is unavailable")
    except OSError as error:
        raise ValueError("requested CUDA device is unavailable") from error


class _SelectedSource:
    """Re-iterable selected view; never retain the source's batch objects."""

    def __init__(self, data, ids):
        self.data = data
        self.sequence_ids = tuple(ids)
        self._chosen = frozenset(ids)

    def __iter__(self):
        for batch in self.data:
            if batch.seq_ix in self._chosen:
                yield batch
            del batch


def _selected_source(data, count, seed):
    from hft.data.datasets import SequenceDataset

    if iter(data) is data:
        raise ValueError("boosting data must be re-iterable")
    ids = list(data.sequence_ids) if isinstance(data, SequenceDataset) else [b.seq_ix for b in data]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("training requires nonempty data with unique sequence IDs")
    if count is not None and count < len(ids):
        positions = np.random.default_rng(seed).choice(len(ids), count, replace=False)
        chosen = {ids[int(i)] for i in positions}
        ids = [i for i in ids if i in chosen]
    if isinstance(data, SequenceDataset):
        return data.select(ids), ids
    return _SelectedSource(data, ids), ids


class XGBoostPredictor(BasePredictor):
    """Independent CPU snapshot with bounded causal feature history."""

    def __init__(self, model):
        if not model.fitted:
            raise ValueError("fit or load the model before prediction")
        self.booster = model.booster.copy()
        self.booster.set_param({"device": "cpu", "nthread": 1})
        self.best_round = model.best_round
        self.state = model.create_feature_state()

    def reset(self):
        self.state.reset()

    def predict_step(self, features):
        values = self.state.update(features)
        prediction = self.booster.inplace_predict(
            values[None], iteration_range=(0, self.best_round)
        )
        result = np.asarray(prediction[0], dtype=np.float32).copy()
        if result.shape != (2,) or not np.isfinite(result).all():
            raise ValueError("nonfinite or invalid model prediction")
        return result


class XGBoostModel(BaseModel):
    """Native two-target vector-leaf XGBoost with a causal F2 input subset."""

    model_kind = "boosting"
    engine = "xgboost"

    def __init__(
        self,
        feature_names=None,
        *,
        feature_recipe="a192-v1",
        feature_calibration=None,
        input_size=112,
        output_size=2,
        max_depth=5,
        min_child_weight=19.74076879748695,
        subsample=0.887847801371473,
        colsample_bytree=0.6003939968101376,
        reg_lambda=0.1755360591963206,
        reg_alpha=0.13997797105735274,
        gamma=2.728581516007416,
    ):
        from hft.utils import FEATURE_COLUMNS

        expected_names = boosting_feature_names(feature_recipe)
        if feature_names is None:
            feature_names = expected_names
        if tuple(feature_names) != expected_names:
            raise ValueError("boosting requires the frozen recipe feature schema")
        if feature_recipe == "a192-v1":
            A192FeatureState(feature_names)
        self.feature_recipe = feature_recipe
        calibration = dict(feature_calibration or {})
        if feature_recipe == "micro4-b-v1":
            calibration = {"max_train_batches": 64, "rows_per_batch": 256, **calibration}
            if (
                set(calibration) != {"max_train_batches", "rows_per_batch"}
                or any(type(v) is not int or v < 1 for v in calibration.values())
                or calibration["rows_per_batch"] < 4
                or calibration["rows_per_batch"] > 19901
            ):
                raise ValueError("invalid feature calibration limits")
        elif calibration:
            raise ValueError("this recipe does not accept calibration limits")
        self.feature_calibration = calibration
        self.feature_parameters = {}
        if input_size != 112 or type(input_size) is not int or output_size != 2:
            raise ValueError("boosting requires canonical 112 inputs and two outputs")
        if type(max_depth) is not int or not 1 <= max_depth <= 16:
            raise ValueError("max_depth must be in [1,16]")
        parameters = dict(
            max_depth=max_depth,
            min_child_weight=min_child_weight,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            reg_lambda=reg_lambda,
            reg_alpha=reg_alpha,
            gamma=gamma,
        )
        for name, value in parameters.items():
            if type(value) not in (int, float) or not isfinite(value) or value < 0:
                raise ValueError(f"invalid tree parameter {name}")
            if name in {"subsample", "colsample_bytree"} and not 0 < value <= 1:
                raise ValueError(f"invalid tree parameter {name}")
        self.input_size = 112
        self.feature_names = tuple(feature_names)
        self.feature_columns = tuple(FEATURE_COLUMNS)
        self.architecture = dict(
            input_size=112, output_size=2, feature_names=list(feature_names), **parameters
        )
        if feature_recipe != "a192-v1":
            self.architecture.update(feature_recipe=feature_recipe, feature_calibration=calibration)
        self.tree_parameters = parameters
        self.resolved_config = {"model": self.architecture.copy()}
        self.booster = None
        self.fitted = self._loaded = False
        self.trained_rounds = self.best_round = 0
        self.history = []
        self.training_state = {}
        self.validation_report = None

    def create_feature_state(self) -> A192FeatureState | BoostingFeatureState:
        """Create independent causal state from fitted feature parameters."""
        if self.feature_recipe == "a192-v1":
            return A192FeatureState(self.feature_names)
        return BoostingFeatureState(
            self.feature_recipe, self.feature_names, self.feature_parameters
        )

    def validate_batch(self, batch):
        batch.validate()
        if batch.features.shape[1] != 112 or (
            batch.feature_columns is not None
            and tuple(batch.feature_columns) != self.feature_columns
        ):
            raise ValueError("boosting requires canonical feature column order and width")

    def _matrix(self, source, count, *, scored=False):
        from hft.utils import SEQUENCE_LENGTH

        size = len(source.sequence_ids) if hasattr(source, "sequence_ids") else len(source)
        steps = (
            np.arange(99, SEQUENCE_LENGTH, dtype=np.int64)
            if count is None
            else np.linspace(99, SEQUENCE_LENGTH - 1, count, dtype=np.int64)
        )
        x = np.empty((size * len(steps), len(self.feature_names)), np.float32)
        y = np.empty((len(x), 2), np.float32)
        offset = 0
        for batch in source:
            self.validate_batch(batch)
            if batch.targets is None:
                raise ValueError("training requires finite targets")
            values = self.create_feature_state().transform(batch.features)
            selected = steps
            if scored:
                if batch.is_scored is None:
                    raise ValueError("early stopping requires official scored validation")
                selected = steps[batch.is_scored[steps] & batch.need_prediction[steps]]
            stop = offset + len(selected)
            x[offset:stop], y[offset:stop] = values[selected], batch.targets[selected]
            offset = stop
        if offset == 0:
            raise ValueError("validation has no scored rows")
        return x[:offset], y[:offset], steps

    def fit(self, train_data, *, val_data=None, training, checkpoint_dir=None):
        import time
        from dataclasses import asdict

        from loguru import logger

        from hft.data.datasets import SequenceDataset
        from hft.evaluation.evaluator import evaluate
        from hft.models.training import describe_source
        from hft.utils import weighted_pearson

        if self._loaded:
            raise ValueError(
                "fit on a loaded boosting artifact is not supported; create a fresh model"
            )
        if not isinstance(training, BoostingTrainingConfig):
            raise ValueError("XGBoost requires BoostingTrainingConfig")
        if val_data is not None and iter(val_data) is val_data:
            raise ValueError("validation data must be re-iterable")
        source, ids = _selected_source(train_data, training.max_train_batches, training.seed)
        val_ids = (
            []
            if val_data is None
            else list(val_data.sequence_ids)
            if isinstance(val_data, SequenceDataset)
            else [b.seq_ix for b in val_data]
        )
        if set(ids).intersection(val_ids):
            raise ValueError("train/validation sequence IDs overlap")
        if training.early_stopping_rounds and val_data is None:
            raise ValueError("early stopping requires scored validation")
        xgb = _native_library()
        _preflight_device(xgb, training.device)
        self.fitted = False
        start = time.perf_counter()
        # Calibrate on the same selected training source before materialization.
        calibration_steps = (
            np.arange(99, 20000, dtype=np.int64)
            if training.rows_per_batch is None
            else np.linspace(99, 19999, training.rows_per_batch, dtype=np.int64)
        )
        self.feature_parameters = fit_boosting_features(
            self.feature_recipe, source, calibration_steps, self.feature_calibration
        )
        self.history = []
        self.validation_report = None
        x, y, steps = self._matrix(source, training.rows_per_batch)
        train = xgb.QuantileDMatrix(
            x,
            label=y,
            feature_names=list(self.feature_names),
            max_bin=256,
            nthread=training.threads,
        )
        evaluations = [(train, "train")]
        monitor_ids = []
        monitor_targets = None
        if training.early_stopping_rounds:
            monitor, monitor_ids = _selected_source(
                val_data, training.validation_sample_batches, training.validation_sample_seed
            )
            vx, monitor_targets, _ = self._matrix(monitor, None, scored=True)
            valid = xgb.QuantileDMatrix(
                vx,
                label=monitor_targets,
                ref=train,
                max_bin=256,
                feature_names=list(self.feature_names),
                nthread=training.threads,
            )
            evaluations.append((valid, "monitor"))
        model = self
        monitor_score = {}

        class Progress(xgb.callback.TrainingCallback):
            def __init__(self):
                self.best_score = float("-inf")
                self.best_iteration = 0

            def after_iteration(self, estimator, epoch, evals_log):
                row = {
                    "round": epoch + 1,
                    "rmse": float(evals_log["train"]["rmse"][-1]),
                    "elapsed_seconds": time.perf_counter() - start,
                }
                if "monitor" in evals_log:
                    # XGBoost's eval log rounds custom metrics to six decimals.
                    # Keep original precision for history and stopping decisions.
                    row["global_wp"] = monitor_score["value"]
                    if row["global_wp"] > self.best_score:
                        self.best_score = row["global_wp"]
                        self.best_iteration = epoch
                        estimator.set_attr(
                            best_iteration=str(epoch), best_score=str(self.best_score)
                        )
                model.history.append(row)
                if training.log_every_rounds and (epoch + 1) % training.log_every_rounds == 0:
                    logger.info(
                        "Boosting round={}/{} rmse={:.6g} monitor_wp={} elapsed={:.2f}s",
                        epoch + 1,
                        training.rounds,
                        row["rmse"],
                        row.get("global_wp"),
                        row["elapsed_seconds"],
                    )
                return bool(
                    training.early_stopping_rounds
                    and epoch - self.best_iteration >= training.early_stopping_rounds
                )

        train_identity = id(train)

        def metric(predictions, matrix):
            if id(matrix) == train_identity:
                return "global_wp", 0.0
            p = np.asarray(predictions).reshape(-1, 2)
            value = np.mean([weighted_pearson(monitor_targets[:, i], p[:, i]) for i in range(2)])
            monitor_score["value"] = float(value)
            return "global_wp", float(value)

        parameters = dict(
            self.tree_parameters,
            booster="gbtree",
            tree_method="hist",
            multi_strategy="multi_output_tree",
            objective="reg:squarederror",
            max_bin=256,
            learning_rate=training.learning_rate,
            device=training.device,
            seed=training.seed,
            nthread=training.threads,
        )
        self.booster = xgb.train(
            parameters,
            train,
            num_boost_round=training.rounds,
            evals=evaluations,
            verbose_eval=False,
            callbacks=[Progress()],
            custom_metric=metric if training.early_stopping_rounds else None,
            early_stopping_rounds=None,
        )
        actual_device = json.loads(self.booster.save_config())["learner"]["generic_param"]["device"]
        if training.device.startswith("cuda") and not actual_device.startswith("cuda"):
            raise ValueError("XGBoost did not use the requested CUDA device")
        self.trained_rounds = self.booster.num_boosted_rounds()
        self.best_round = (
            self.booster.best_iteration + 1
            if training.early_stopping_rounds
            else self.trained_rounds
        )
        self.training_state = dict(
            train_seq_ids=ids,
            train_batches=len(ids),
            train_rows=len(x),
            train_steps=steps.tolist(),
            monitor_seq_ids=monitor_ids,
            training=asdict(training),
            actual_device=actual_device,
            xgboost_version=xgb.__version__,
            source=describe_source(source),
            fit_seconds=time.perf_counter() - start,
        )
        self.fitted = True
        evaluations.clear()
        del train, x, y
        if val_data is not None:
            self.validation_report = evaluate(
                self, val_data, split="valid", scoring_policy="official"
            )
            self.validation_report.update(
                scope="limited" if getattr(val_data, "max_sequences", None) else "full",
                validation_seq_ids=val_ids,
            )
        if checkpoint_dir is not None:
            from pathlib import Path

            self.save(Path(checkpoint_dir) / f"round-{self.trained_rounds:06d}")
        return self

    def create_predictor(self):
        return XGBoostPredictor(self)

    def predict(self, data):
        runtime = self.create_predictor()
        seen = set()
        for batch in data:
            self.validate_batch(batch)
            if batch.seq_ix in seen:
                raise ValueError("duplicate prediction sequence ID")
            seen.add(batch.seq_ix)
            runtime.reset()
            features = runtime.state.transform(batch.features)
            values = runtime.booster.inplace_predict(features, iteration_range=(0, self.best_round))
            predictions = np.asarray(values, dtype=np.float32).copy()
            if predictions.shape != (len(batch.steps), 2) or not np.isfinite(predictions).all():
                raise ValueError("nonfinite model output")
            yield PredictionBatch(batch, predictions)

    def save(self, path):
        from .artifacts import save_model

        save_model(self, path)

    @classmethod
    def load(cls, path):
        from .artifacts import load_model

        model = load_model(path)
        if not isinstance(model, cls):
            raise ValueError("artifact does not contain XGBoost")
        return model
