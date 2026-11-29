"""Copied as solution.py; imports only deployment dependencies."""

import hashlib
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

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
        return np.asarray([self.update(row) for row in values], np.float32).reshape(
            len(values), len(self.feature_names)
        )
BOOSTING_SCHEMAS = {'b252-v1': '045c016447ebb3b827acef085a338f03201dca7765925dfb532f9973d30bd19a', 'micro4-b-v1': '72f32f9f150e1eec11d911881411ca3acf98e75d8c7b31d544abdde6ff58d2bc'}


class PredictionModel:
    def __init__(self):
        root = Path(__file__).resolve().parent
        metadata = json.loads((root / "deployment.json").read_text(encoding="utf-8"))
        version = metadata.get("format_version")
        if type(version) is not int or version not in (2, 3, 4, 5, 6):
            raise ValueError("unsupported deployment format")
        self.input_size = metadata.get("input_size")
        if type(self.input_size) is not int or self.input_size <= 0:
            raise ValueError("invalid deployment input size")
        self.boosting = version in (5, 6)
        if self.boosting:
            names = metadata.get("feature_names")
            recipe = metadata.get("feature_recipe") if version == 6 else "a192-v1"
            expected_hash = (
                "8b05e802a50e0db1148dddcd1e0d5d42a3e669250635278fcb301c87743d3d2c"
                if version == 5
                else BOOSTING_SCHEMAS.get(recipe)
            )
            if (
                A192FeatureState is None
                or metadata.get("kind") != "boosting"
                or metadata.get("engine") != "xgboost_onnx"
                or self.input_size != 112
                or metadata.get("feature_columns") != A192FeatureState.canonical_columns()
                or not isinstance(names, list)
                or expected_hash is None
                or hashlib.sha256(json.dumps(names, separators=(",", ":")).encode()).hexdigest()
                != expected_hash
                or metadata.get("feature_schema_sha256") != expected_hash
            ):
                raise ValueError("invalid boosting deployment schema")
            if version == 5:
                self.feature_state = A192FeatureState(names)
            else:
                if BoostingFeatureState is None:
                    raise ValueError("missing feature implementation")
                parameters = metadata.get("feature_parameters")
                self.feature_state = BoostingFeatureState(recipe, names, parameters)
                parameter_hash = hashlib.sha256(
                    json.dumps(
                        self.feature_state.parameters,
                        sort_keys=True,
                        separators=(",", ":"),
                        allow_nan=False,
                    ).encode()
                ).hexdigest()
                if parameter_hash != metadata.get("feature_parameters_sha256"):
                    raise ValueError("invalid feature parameter hash")
            self.state_specs = []
        elif version == 2:
            if any(
                type(metadata.get(key)) is not int or metadata[key] <= 0
                for key in ("num_layers", "hidden_size")
            ):
                raise ValueError("invalid deployment hidden shape")
            self.hidden_shape = (metadata["num_layers"], 1, metadata["hidden_size"])
            self.state_specs = [
                dict(
                    input="hidden",
                    output="next_hidden",
                    shape=list(self.hidden_shape),
                    dtype="float32",
                )
            ]
        else:
            canonical = [
                f"i{i}_{group}{j}"
                for i in range(2)
                for group, count in (("p", 22), ("v", 22), ("dp", 4), ("dv", 4))
                for j in range(count)
            ] + [f"a{i}" for i in range(8)]
            if (
                metadata.get("kind") != "deeplob"
                or self.input_size != 112
                or metadata.get("feature_columns") != canonical
            ):
                raise ValueError("invalid DeepLOB feature schema")
            self.state_specs = metadata.get("states")
            if not isinstance(self.state_specs, list) or (
                len(self.state_specs) != 23 if version == 3 else len(self.state_specs) < 5
            ):
                raise ValueError("invalid state description count")
            for i, spec in enumerate(self.state_specs):
                if (
                    not isinstance(spec, dict)
                    or set(spec) != {"input", "output", "shape", "dtype"}
                    or spec["input"] != f"state_{i}"
                    or spec["output"] != f"next_state_{i}"
                    or spec["dtype"] != "float32"
                    or not isinstance(spec["shape"], list)
                    or len(spec["shape"]) != (4 if i < len(self.state_specs) - 2 else 3)
                    or any(type(d) is not int or d <= 0 for d in spec["shape"])
                ):
                    raise ValueError("invalid state description")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = ort.InferenceSession(
            str(root / "model.onnx"), sess_options=options, providers=["CPUExecutionProvider"]
        )
        inputs = {node.name: node for node in self.session.get_inputs()}
        outputs = {node.name: node for node in self.session.get_outputs()}
        if (
            set(inputs) != {"features", *[s["input"] for s in self.state_specs]}
            or set(outputs) != {"prediction", *[s["output"] for s in self.state_specs]}
            or inputs["features"].shape
            != (["N", len(names)] if self.boosting else [1, 1, self.input_size])
            or inputs["features"].type != "tensor(float)"
            or outputs["prediction"].shape != (["N", 2] if self.boosting else [1, 1, 2])
            or outputs["prediction"].type != "tensor(float)"
        ):
            raise ValueError("deployment does not match ONNX interface")
        for spec in self.state_specs:
            for nodes, key in ((inputs, "input"), (outputs, "output")):
                node = nodes[spec[key]]
                if node.shape != spec["shape"] or node.type != "tensor(float)":
                    raise ValueError("state description does not match ONNX")
        self.states = [np.zeros(s["shape"], np.float32) for s in self.state_specs]
        if version == 2:
            self.hidden = self.states[0]
        self.current_seq_ix = None
        self.previous_step = None
        self.bound = version == 4
        if self.bound:
            self._initialize_buffers()
        self._boosting_bound = self.boosting and recipe == "micro4-b-v1"
        if self._boosting_bound:
            self._boosting_features = np.empty((1, len(names)), np.float32)
            self._boosting_prediction = np.empty((1, 2), np.float32)
            self._boosting_binding = self.session.io_binding()
            self._boosting_references = (
                ort.OrtValue.ortvalue_from_numpy(self._boosting_features),
                ort.OrtValue.ortvalue_from_numpy(self._boosting_prediction),
            )
            self._boosting_binding.bind_ortvalue_input("features", self._boosting_references[0])
            self._boosting_binding.bind_ortvalue_output("prediction", self._boosting_references[1])

    def _initialize_buffers(self):
        """Bind fixed input/output memory once; alternate disjoint state banks."""
        self.features = np.zeros((1, 1, self.input_size), np.float32)
        self.prediction = np.zeros((1, 1, 2), np.float32)
        sizes = [int(np.prod(spec["shape"])) for spec in self.state_specs]
        self._zero_states = self.states
        self._storage = [np.zeros(sum(sizes), np.float32) for _ in range(2)]
        self._banks = []
        for storage in self._storage:
            bank, offset = [], 0
            for spec, size in zip(self.state_specs, sizes, strict=True):
                bank.append(storage[offset : offset + size].reshape(spec["shape"]))
                offset += size
            self._banks.append(bank)
        self._bindings, self._references = [], []
        for index in range(4):
            source = index % 2
            inputs = self._zero_states if index >= 2 else self._banks[source]
            binding = self.session.io_binding()
            references = []
            for name, value in [
                ("features", self.features),
                *[
                    (spec["input"], value)
                    for spec, value in zip(self.state_specs, inputs, strict=True)
                ],
            ]:
                reference = ort.OrtValue.ortvalue_from_numpy(value)
                binding.bind_ortvalue_input(name, reference)
                references.append(reference)
            for name, value in [
                ("prediction", self.prediction),
                *[
                    (spec["output"], value)
                    for spec, value in zip(self.state_specs, self._banks[1 - source], strict=True)
                ],
            ]:
                reference = ort.OrtValue.ortvalue_from_numpy(value)
                binding.bind_ortvalue_output(name, reference)
                references.append(reference)
            self._bindings.append(binding)
            self._references.append(references)
        self._source = 0
        self.states = self._banks[0]

    def _predict_bound(self, state, new_sequence):
        """Compute without allocating output states or traversing them in Python."""
        self.features[0, 0] = state
        # Reset reads immutable zero inputs and writes the inactive bank. Keep
        # the last accepted state intact until the new batch's step succeeds.
        binding = self._bindings[self._source + (2 if new_sequence else 0)]
        self.session.run_with_iobinding(binding)
        target = 1 - self._source
        if not np.isfinite(self.prediction).all() or not np.isfinite(self._storage[target]).all():
            raise ValueError("invalid model prediction or state")
        self._source = target
        self.states = self._banks[target]
        return self.prediction[0, 0]

    def predict(self, data_point):
        seq, step = int(data_point.seq_ix), int(data_point.step_in_seq)
        new_sequence = seq != self.current_seq_ix
        if new_sequence and step != 0:
            raise ValueError("a new sequence must start at step zero")
        if not new_sequence and step != self.previous_step + 1:
            raise ValueError("rows must arrive in sequence order")
        if not 0 <= step < 20_000 or bool(data_point.need_prediction) != (step >= 99):
            raise ValueError("invalid step or warm-up flag")
        state = np.asarray(data_point.state, np.float32)
        if state.shape != (self.input_size,) or not np.isfinite(state).all():
            raise ValueError(f"expected {self.input_size} finite features")
        if self.boosting:
            if new_sequence:
                self.feature_state.reset()
            features = self.feature_state.update(state)
            if data_point.need_prediction:
                if self._boosting_bound:
                    self._boosting_features[0] = features
                    self.session.run_with_iobinding(self._boosting_binding)
                    value = self._boosting_prediction[0]
                else:
                    value = np.asarray(
                        self.session.run(["prediction"], {"features": features[None]})[0][0], np.float32
                    )
                if value.shape != (2,) or not np.isfinite(value).all():
                    raise ValueError("invalid boosting prediction")
                value = value.copy()
            else:
                value = None
            self.current_seq_ix, self.previous_step = seq, step
            return value
        if self.bound:
            value = self._predict_bound(state, new_sequence)
            self.current_seq_ix, self.previous_step = seq, step
            return value.copy() if data_point.need_prediction else None
        states = (
            [np.zeros(s["shape"], np.float32) for s in self.state_specs]
            if new_sequence
            else self.states
        )
        prediction, *next_states = self.session.run(
            ["prediction", *[s["output"] for s in self.state_specs]],
            {
                "features": state.reshape(1, 1, self.input_size),
                **{s["input"]: v for s, v in zip(self.state_specs, states, strict=True)},
            },
        )
        if prediction.shape != (1, 1, 2):
            raise ValueError("invalid model prediction shape")
        value = np.asarray(prediction[0, 0], np.float32)
        if (
            value.shape != (2,)
            or not np.isfinite(value).all()
            or any(
                v.shape != tuple(s["shape"]) or v.dtype != np.float32 or not np.isfinite(v).all()
                for s, v in zip(self.state_specs, next_states, strict=True)
            )
        ):
            raise ValueError("invalid model prediction or state")
        self.current_seq_ix, self.previous_step, self.states = seq, step, next_states
        if hasattr(self, "hidden_shape"):
            self.hidden = self.states[0]
        return value.copy() if data_point.need_prediction else None
