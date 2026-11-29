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


class PredictionModel:
    def __init__(self):
        root = Path(__file__).resolve().parent
        metadata = json.loads((root / "deployment.json").read_text(encoding="utf-8"))
        version = metadata.get("format_version")
        if type(version) is not int or version not in (2, 3, 4, 5):
            raise ValueError("unsupported deployment format")
        self.input_size = metadata.get("input_size")
        if type(self.input_size) is not int or self.input_size <= 0:
            raise ValueError("invalid deployment input size")
        self.boosting = version == 5
        if self.boosting:
            names = metadata.get("feature_names")
            if (
                A192FeatureState is None
                or metadata.get("kind") != "boosting"
                or metadata.get("engine") != "xgboost_onnx"
                or self.input_size != 112
                or metadata.get("feature_columns") != A192FeatureState.canonical_columns()
                or not isinstance(names, list)
                or hashlib.sha256(json.dumps(names, separators=(",", ":")).encode()).hexdigest()
                != "8b05e802a50e0db1148dddcd1e0d5d42a3e669250635278fcb301c87743d3d2c"
                or metadata.get("feature_schema_sha256")
                != "8b05e802a50e0db1148dddcd1e0d5d42a3e669250635278fcb301c87743d3d2c"
            ):
                raise ValueError("invalid boosting deployment schema")
            self.feature_state = A192FeatureState(names)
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
            != (["N", 192] if self.boosting else [1, 1, self.input_size])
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
